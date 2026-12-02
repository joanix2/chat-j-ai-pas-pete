"""Bases expérimentales SQLite : une base = un fichier, séparé de la base interne de l'application.

Toute interaction passe par des objets SQLAlchemy (tables réfléchies, paramètres liés) : aucun
identifiant fourni par l'utilisateur n'est concaténé dans du SQL.
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import json
import re
import sqlite3
import tempfile
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable, Mapping

from sqlalchemy import (Boolean, Date, DateTime, Engine, Float, Integer, MetaData, String, Table, and_, cast,
                        create_engine, delete, event, func, insert, or_, select, update)
from sqlalchemy.engine import Connection

from ..schema.model import Attribute, Entity, Relationship, Schema
from ..schema.relational import build_metadata

MAX_IMPORT_ROWS = 200_000
MAX_PAGE = 1000
ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
SQLITE_MAGIC = b"SQLite format 3\x00"


class DatabaseError(ValueError):
    """Erreur d'usage d'une base expérimentale (table inconnue, ligne invalide...)."""


def _fk_pragma(dbapi_conn, _record) -> None:
    cur = dbapi_conn.cursor()
    cur.execute("PRAGMA foreign_keys=ON")
    cur.close()


def make_engine(path: Path, foreign_keys: bool = True) -> Engine:
    engine = create_engine(f"sqlite+pysqlite:///{path}")
    if foreign_keys:
        event.listen(engine, "connect", _fk_pragma)
    return engine


def jsonable(value: Any) -> Any:
    if isinstance(value, (dt.datetime, dt.date)):
        return value.isoformat(sep=" ") if isinstance(value, dt.datetime) else value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, bytes):
        return value.hex()
    return value


def _coerce(column, value: Any) -> Any:
    """Convertit une valeur JSON/CSV vers le type Python attendu par la colonne."""
    if value is None or (isinstance(value, str) and value == "" and not _is_text(column)):
        return None
    t = column.type
    try:
        if isinstance(t, Boolean):
            if isinstance(value, str):
                v = value.strip().lower()
                if v in ("1", "true", "vrai", "t", "yes", "oui"):
                    return True
                if v in ("0", "false", "faux", "f", "no", "non"):
                    return False
                raise ValueError(value)
            return bool(value)
        if isinstance(t, Integer):
            return int(value)
        if isinstance(t, Float):
            return float(value)
        if isinstance(t, DateTime):
            return value if isinstance(value, dt.datetime) else dt.datetime.fromisoformat(str(value))
        if isinstance(t, Date):
            return value if isinstance(value, dt.date) else dt.date.fromisoformat(str(value)[:10])
    except (ValueError, TypeError):
        raise DatabaseError(f"valeur invalide pour {column.table.name}.{column.name} ({t}) : {value!r}") from None
    return value if isinstance(value, str) else str(value)


def _is_text(column) -> bool:
    return not isinstance(column.type, (Boolean, Integer, Float, Date, DateTime))


def _sql_type_name(t: Any) -> str:
    if isinstance(t, Boolean):
        return "BOOLEAN"
    if isinstance(t, DateTime):
        return "DATETIME"
    if isinstance(t, Date):
        return "DATE"
    if isinstance(t, Integer):
        return "INTEGER"
    if isinstance(t, Float):
        return "FLOAT"
    name = str(t).upper()
    if any(k in name for k in ("INT",)):
        return "INTEGER"
    if any(k in name for k in ("REAL", "FLOA", "DOUB", "NUMERIC", "DECIMAL")):
        return "FLOAT"
    if "BOOL" in name:
        return "BOOLEAN"
    if "DATETIME" in name or "TIMESTAMP" in name:
        return "DATETIME"
    if name == "DATE":
        return "DATE"
    return "TEXT"


class ExperimentalDatabase:
    def __init__(self, path: Path):
        self.path = path
        self.engine = make_engine(path)

    def dispose(self) -> None:
        self.engine.dispose()

    # -- création / réflexion ---------------------------------------------
    def create_from_schema(self, schema: Schema) -> None:
        build_metadata(schema).create_all(self.engine)

    def reflect(self) -> MetaData:
        md = MetaData()
        md.reflect(self.engine)
        return md

    def table(self, name: str, md: MetaData | None = None) -> Table:
        md = md or self.reflect()
        if name not in md.tables:
            raise DatabaseError(f"table inconnue « {name} »")
        return md.tables[name]

    def reverse_schema(self, name: str = "imported") -> Schema:
        """Schéma conceptuel déduit de la base (utilisé à l'import SQLite)."""
        md = self.reflect()
        entities, rels = [], []
        for t in md.sorted_tables:
            entities.append(Entity(
                name=t.name,
                attributes=[Attribute(name=c.name, type=_sql_type_name(c.type), nullable=bool(c.nullable),
                                      primary_key=bool(c.primary_key), unique=bool(c.unique)) for c in t.columns],
            ))
            for fk in t.foreign_keys:
                rels.append(Relationship(source=t.name, source_attribute=fk.parent.name,
                                         target=fk.column.table.name, target_attribute=fk.column.name))
        return Schema(name=name, entities=entities, relationships=rels)

    def tables(self) -> list[dict[str, Any]]:
        md = self.reflect()
        out = []
        with self.engine.connect() as conn:
            for t in md.sorted_tables:
                out.append({
                    "name": t.name,
                    "rows": conn.execute(select(func.count()).select_from(t)).scalar_one(),
                    "columns": [{"name": c.name, "type": _sql_type_name(c.type), "nullable": bool(c.nullable),
                                 "primary_key": bool(c.primary_key)} for c in t.columns],
                    "foreign_keys": [{"column": fk.parent.name, "references": f"{fk.column.table.name}.{fk.column.name}"}
                                     for fk in t.foreign_keys],
                })
        return out

    # -- lecture -----------------------------------------------------------
    def rows(self, table: str, offset: int = 0, limit: int = 50, sort: str | None = None, descending: bool = False,
             filters: Iterable[Mapping[str, Any]] = (), search: str | None = None) -> dict[str, Any]:
        t = self.table(table)
        limit = max(1, min(limit, MAX_PAGE))
        conds = []
        for f in filters:
            col = t.columns.get(f.get("column", ""))
            if col is None:
                raise DatabaseError(f"colonne inconnue « {f.get('column')} »")
            op, val = f.get("op", "eq"), f.get("value")
            if op == "is_null":
                conds.append(col.is_(None))
            elif op == "not_null":
                conds.append(col.is_not(None))
            elif op == "like":
                conds.append(col.like(str(val)))
            elif op in ("eq", "neq", "gt", "gte", "lt", "lte"):
                v = _coerce(col, val)
                conds.append({"eq": col == v, "neq": col != v, "gt": col > v, "gte": col >= v,
                              "lt": col < v, "lte": col <= v}[op])
            else:
                raise DatabaseError(f"opérateur de filtre inconnu « {op} »")
        if search:
            like = f"%{search}%"
            conds.append(or_(*[cast(c, String).like(like) for c in t.columns]))
        where = and_(*conds) if conds else None
        q = select(t)
        cq = select(func.count()).select_from(t)
        if where is not None:
            q, cq = q.where(where), cq.where(where)
        if sort:
            col = t.columns.get(sort)
            if col is None:
                raise DatabaseError(f"colonne de tri inconnue « {sort} »")
            q = q.order_by(col.desc() if descending else col.asc())
        elif t.primary_key.columns:
            q = q.order_by(*t.primary_key.columns)
        with self.engine.connect() as conn:
            total = conn.execute(cq).scalar_one()
            result = conn.execute(q.limit(limit).offset(max(0, offset)))
            cols = list(result.keys())
            rows = [{k: jsonable(v) for k, v in zip(cols, r)} for r in result.fetchall()]
        return {"table": table, "columns": cols, "rows": rows, "total": total, "offset": offset, "limit": limit,
                "primary_key": [c.name for c in t.primary_key.columns]}

    def sample_values(self, table: str, column: str, limit: int = 20) -> list[Any]:
        """Valeurs distinctes non nulles, triées (déterministe) : source du fournisseur `database.values`."""
        try:
            t = self.table(table)
        except DatabaseError:
            return []
        col = t.columns.get(column)
        if col is None:
            return []
        with self.engine.connect() as conn:
            res = conn.execute(select(col).where(col.is_not(None)).distinct().order_by(col).limit(limit))
            return [r[0] for r in res.fetchall()]

    # -- écriture ----------------------------------------------------------
    def _pk_where(self, t: Table, pk: Mapping[str, Any]):
        pk_cols = list(t.primary_key.columns)
        if not pk_cols:
            raise DatabaseError(f"la table « {t.name} » n'a pas de clé primaire : modification impossible")
        if set(pk) != {c.name for c in pk_cols}:
            raise DatabaseError(f"clé primaire attendue : {', '.join(c.name for c in pk_cols)}")
        return and_(*[c == _coerce(c, pk[c.name]) for c in pk_cols])

    def _values(self, t: Table, values: Mapping[str, Any], partial: bool) -> dict[str, Any]:
        unknown = set(values) - set(t.columns.keys())
        if unknown:
            raise DatabaseError(f"colonnes inconnues : {', '.join(sorted(unknown))}")
        return {k: _coerce(t.columns[k], v) for k, v in values.items()}

    def insert_row(self, table: str, values: Mapping[str, Any]) -> dict[str, Any]:
        t = self.table(table)
        data = self._values(t, values, False)
        try:
            with self.engine.begin() as conn:
                res = conn.execute(insert(t).values(**data))
                pk_vals = dict(zip((c.name for c in t.primary_key.columns), res.inserted_primary_key or ()))
                row = conn.execute(select(t).where(self._pk_where(t, pk_vals))).mappings().first() if pk_vals else None
        except Exception as e:  # noqa: BLE001 - erreurs d'intégrité remontées proprement
            raise DatabaseError(_db_message(e)) from None
        return {k: jsonable(v) for k, v in (row or {}).items()}

    def update_row(self, table: str, pk: Mapping[str, Any], values: Mapping[str, Any]) -> dict[str, Any]:
        t = self.table(table)
        data = self._values(t, values, True)
        if not data:
            raise DatabaseError("aucune valeur à modifier")
        where = self._pk_where(t, pk)
        try:
            with self.engine.begin() as conn:
                res = conn.execute(update(t).where(where).values(**data))
                if res.rowcount == 0:
                    raise DatabaseError("ligne introuvable")
                new_pk = {c.name: data.get(c.name, _coerce(c, pk[c.name])) for c in t.primary_key.columns}
                row = conn.execute(select(t).where(self._pk_where(t, new_pk))).mappings().first()
        except DatabaseError:
            raise
        except Exception as e:  # noqa: BLE001
            raise DatabaseError(_db_message(e)) from None
        return {k: jsonable(v) for k, v in (row or {}).items()}

    def delete_row(self, table: str, pk: Mapping[str, Any]) -> None:
        t = self.table(table)
        where = self._pk_where(t, pk)
        try:
            with self.engine.begin() as conn:
                if conn.execute(delete(t).where(where)).rowcount == 0:
                    raise DatabaseError("ligne introuvable")
        except DatabaseError:
            raise
        except Exception as e:  # noqa: BLE001
            raise DatabaseError(_db_message(e)) from None

    def clear(self, tables: Iterable[str] | None = None) -> None:
        md = self.reflect()
        names = set(tables) if tables is not None else set(md.tables)
        with self.engine.begin() as conn:
            for t in reversed(md.sorted_tables):
                if t.name in names:
                    conn.execute(delete(t))

    # -- import / export -----------------------------------------------------
    def export_json(self) -> dict[str, list[dict[str, Any]]]:
        md = self.reflect()
        out: dict[str, list[dict[str, Any]]] = {}
        with self.engine.connect() as conn:
            for t in md.sorted_tables:
                res = conn.execute(select(t))
                keys = list(res.keys())
                out[t.name] = [{k: jsonable(v) for k, v in zip(keys, r)} for r in res.fetchall()]
        return out

    def export_csv(self, table: str) -> str:
        t = self.table(table)
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow([c.name for c in t.columns])
        with self.engine.connect() as conn:
            for r in conn.execute(select(t)):
                w.writerow(["" if v is None else jsonable(v) for v in r])
        return buf.getvalue()

    def export_sqlite_bytes(self) -> bytes:
        """Copie cohérente de la base (API de sauvegarde SQLite)."""
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "export.sqlite"
            src = sqlite3.connect(self.path)
            dst = sqlite3.connect(dest)
            try:
                src.backup(dst)
            finally:
                dst.close()
                src.close()
            return dest.read_bytes()

    def import_rows(self, table: str, rows: list[Mapping[str, Any]], replace: bool = False) -> int:
        if len(rows) > MAX_IMPORT_ROWS:
            raise DatabaseError(f"trop de lignes ({len(rows)} > {MAX_IMPORT_ROWS})")
        md = self.reflect()
        t = self.table(table, md)
        converted = []
        for i, r in enumerate(rows, start=1):
            unknown = set(r) - set(t.columns.keys())
            if unknown:
                raise DatabaseError(f"ligne {i} : colonnes inconnues {', '.join(sorted(unknown))}")
            try:
                converted.append({k: _coerce(t.columns[k], v) for k, v in r.items()})
            except DatabaseError as e:
                raise DatabaseError(f"ligne {i} : {e}") from None
        try:
            with self.engine.begin() as conn:
                if replace:
                    conn.execute(delete(t))
                if converted:
                    conn.execute(insert(t), converted)
        except Exception as e:  # noqa: BLE001
            raise DatabaseError(_db_message(e)) from None
        return len(converted)

    def import_csv(self, table: str, text: str, replace: bool = False) -> int:
        reader = csv.DictReader(io.StringIO(text))
        if not reader.fieldnames:
            raise DatabaseError("CSV vide ou sans en-tête")
        return self.import_rows(table, list(reader), replace)

    def import_json(self, data: Any, table: str | None = None, replace: bool = False) -> dict[str, int]:
        if isinstance(data, list):
            if not table:
                raise DatabaseError("table requise pour importer une liste de lignes")
            return {table: self.import_rows(table, data, replace)}
        if isinstance(data, dict):
            md = self.reflect()
            counts = {}
            if replace:
                self.clear([k for k in data if k in md.tables])
            for t in md.sorted_tables:  # ordre parents -> enfants
                if t.name in data:
                    counts[t.name] = self.import_rows(t.name, data[t.name], False)
            unknown = set(data) - set(md.tables)
            if unknown:
                raise DatabaseError(f"tables inconnues : {', '.join(sorted(unknown))}")
            return counts
        raise DatabaseError("JSON attendu : liste de lignes ou objet {table: lignes}")


def _db_message(e: Exception) -> str:
    msg = str(getattr(e, "orig", e))
    return f"erreur d'intégrité ou de saisie : {msg}"


def is_sqlite_file(data: bytes) -> bool:
    return data[:16] == SQLITE_MAGIC
