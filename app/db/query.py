"""Console SQL en lecture seule : analyse SQLGlot + connexion SQLite en lecture seule + limites de ressources."""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import sqlglot
from sqlalchemy import create_engine, event, text
from sqlglot import exp
from sqlglot.errors import SqlglotError

from .experimental import DatabaseError, jsonable

MAX_SQL_LENGTH = 20_000
DEFAULT_MAX_ROWS = 1000
DEFAULT_TIMEOUT = 5.0

_FORBIDDEN_NODES = (exp.Insert, exp.Update, exp.Delete, exp.Create, exp.Drop, exp.Alter, exp.Command, exp.Pragma,
                    exp.Attach, exp.Detach, exp.Merge, exp.Copy, exp.Transaction, exp.Commit, exp.Rollback,
                    exp.Use, exp.Set)
_FORBIDDEN_FUNCTIONS = {"load_extension", "readfile", "writefile", "edit"}
_READ_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}


class UnsafeQueryError(DatabaseError):
    """Requête refusée par la politique de lecture seule."""


def check_readonly(sql: str) -> exp.Expression:
    """Analyse `sql` et vérifie qu'il s'agit d'une unique requête de lecture. Retourne l'arbre SQLGlot."""
    if len(sql) > MAX_SQL_LENGTH:
        raise UnsafeQueryError(f"requête trop longue (> {MAX_SQL_LENGTH} caractères)")
    try:
        statements = [s for s in sqlglot.parse(sql, read="sqlite") if s is not None]
    except SqlglotError as e:
        raise DatabaseError(f"SQL invalide : {str(e).splitlines()[0]}") from None
    if len(statements) != 1:
        raise UnsafeQueryError("une seule requête est autorisée")
    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.Union, exp.Subquery, exp.With)) and not tree.find(exp.Select):
        raise UnsafeQueryError("seules les requêtes SELECT sont autorisées")
    if isinstance(tree, exp.Command):
        raise UnsafeQueryError("commande non autorisée")
    for node in tree.walk():
        if isinstance(node, _FORBIDDEN_NODES):
            raise UnsafeQueryError(f"instruction non autorisée : {type(node).__name__}")
        if isinstance(node, (exp.Anonymous, exp.Func)):
            name = (node.name or node.sql_name() or "").lower()
            if name in _FORBIDDEN_FUNCTIONS:
                raise UnsafeQueryError(f"fonction non autorisée : {name}")
    return tree


def _authorizer(action, arg1, arg2, dbname, source):
    return sqlite3.SQLITE_OK if action in _READ_ACTIONS else sqlite3.SQLITE_DENY


def run_readonly(path: Path, sql: str, params: Mapping[str, Any] | Sequence[Any] | None = None,
                 max_rows: int = DEFAULT_MAX_ROWS, timeout: float = DEFAULT_TIMEOUT) -> dict[str, Any]:
    """Exécute `sql` (après vérification) sur une connexion en lecture seule.

    Trois garde-fous cumulés : analyse SQLGlot, ouverture SQLite `mode=ro` + `query_only` + autorisateur
    qui refuse toute action autre que la lecture, et interruption par délai (`progress_handler`).
    Les paramètres sont toujours liés (paramètres nommés `:nom`).
    """
    check_readonly(sql)
    if isinstance(params, Sequence) and not isinstance(params, (str, bytes)):
        raise DatabaseError("utiliser des paramètres nommés (:nom)")
    engine = create_engine(f"sqlite+pysqlite:///file:{path}?mode=ro&uri=true")
    deadline = time.monotonic() + timeout

    @event.listens_for(engine, "connect")
    def _setup(dbapi_conn, _rec):  # noqa: ANN001
        dbapi_conn.execute("PRAGMA query_only=ON")
        dbapi_conn.set_authorizer(_authorizer)
        dbapi_conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)

    started = time.monotonic()
    try:
        with engine.connect() as conn:
            res = conn.execute(text(sql), dict(params or {}))
            if not res.returns_rows:
                raise UnsafeQueryError("la requête ne retourne pas de lignes")
            cols = list(res.keys())
            fetched = res.fetchmany(max_rows + 1)
    except DatabaseError:
        raise
    except Exception as e:  # noqa: BLE001
        msg = str(getattr(e, "orig", e))
        if "interrupted" in msg:
            raise DatabaseError(f"requête interrompue : délai de {timeout}s dépassé") from None
        raise DatabaseError(f"erreur d'exécution : {msg}") from None
    finally:
        engine.dispose()
    truncated = len(fetched) > max_rows
    rows = [[jsonable(v) for v in r] for r in fetched[:max_rows]]
    return {"columns": cols, "rows": rows, "row_count": len(rows), "truncated": truncated,
            "elapsed_ms": round((time.monotonic() - started) * 1000, 2)}
