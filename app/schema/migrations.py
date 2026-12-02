"""Migrations de schéma avec Alembic (autogenerate + opérations), pour des bases SQLite.

Principe : on compare les métadonnées SQLAlchemy dérivées du schéma cible à l'état *réel* de la base
(`compare_metadata`). L'aperçu rejoue la migration sur une copie temporaire de la base et enregistre les
instructions SQL émises ; l'application l'exécute sur la base réelle avec les opérations Alembic
(`batch_alter_table` pour les modifications que SQLite ne supporte pas nativement).

Limites documentées : SQLite sans clés étrangères actives pendant la migration ; les contraintes sans
nom (colonne `unique=True` réfléchie) ne sont pas comparées finement ; le downgrade n'est que rendu
(script Python), pas appliqué : on migre « en avant » vers une version précédente du schéma.
"""
from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from alembic.autogenerate import produce_migrations, render_python_code
from alembic.migration import MigrationContext
from alembic.operations import Operations, ops
from sqlalchemy import Column, MetaData, event

from ..db.experimental import make_engine
from .model import Schema
from .relational import NAMING, build_metadata


@dataclass
class MigrationPlan:
    operations: list[dict[str, Any]]
    python: str
    downgrade_python: str
    sql: list[str]
    destructive: bool
    empty: bool

    def to_dict(self) -> dict[str, Any]:
        return {"operations": self.operations, "python": self.python, "downgrade_python": self.downgrade_python,
                "sql": self.sql, "destructive": self.destructive, "empty": self.empty}


def _ctx(conn) -> MigrationContext:
    return MigrationContext.configure(conn, opts={"compare_type": True, "compare_server_default": False,
                                                  "render_as_batch": True})


def _describe(op: Any) -> list[dict[str, Any]]:
    if isinstance(op, ops.CreateTableOp):
        return [{"op": "create_table", "table": op.table_name, "destructive": False,
                 "description": f"Créer la table {op.table_name} ({', '.join(c.name for c in op.columns if isinstance(c, Column))})"}]
    if isinstance(op, ops.DropTableOp):
        return [{"op": "drop_table", "table": op.table_name, "destructive": True,
                 "description": f"Supprimer la table {op.table_name} (données perdues)"}]
    if isinstance(op, ops.ModifyTableOps):
        out = []
        for s in op.ops:
            if isinstance(s, ops.AddColumnOp):
                out.append({"op": "add_column", "table": op.table_name, "column": s.column.name, "destructive": False,
                            "description": f"Ajouter {op.table_name}.{s.column.name} ({s.column.type})"})
            elif isinstance(s, ops.DropColumnOp):
                out.append({"op": "drop_column", "table": op.table_name, "column": s.column_name, "destructive": True,
                            "description": f"Supprimer {op.table_name}.{s.column_name} (données perdues)"})
            elif isinstance(s, ops.AlterColumnOp):
                changes = []
                if s.modify_type is not None:
                    changes.append(f"type {s.existing_type} -> {s.modify_type}")
                if s.modify_nullable is not None:
                    changes.append("NULL autorisé" if s.modify_nullable else "NOT NULL")
                out.append({"op": "alter_column", "table": op.table_name, "column": s.column_name,
                            "destructive": s.modify_type is not None or s.modify_nullable is False,
                            "description": f"Modifier {op.table_name}.{s.column_name} : {', '.join(changes) or 'défaut'}"})
            else:
                out.append({"op": type(s).__name__, "table": op.table_name, "destructive": isinstance(s, ops.DropConstraintOp),
                            "description": f"{type(s).__name__} sur {op.table_name}"})
        return out
    return [{"op": type(op).__name__, "table": getattr(op, "table_name", None), "destructive": False,
             "description": type(op).__name__}]


def _autogen(conn, metadata: MetaData):
    return produce_migrations(_ctx(conn), metadata)


def plan_migration(db_path: Path, target: Schema) -> MigrationPlan:
    """Calcule la migration entre l'état réel de la base et le schéma cible, sans toucher à la base."""
    metadata = build_metadata(target)
    engine = make_engine(db_path, foreign_keys=False)
    try:
        with engine.connect() as conn:
            script = _autogen(conn, metadata)
    finally:
        engine.dispose()
    up = script.upgrade_ops
    operations = [d for op in up.ops for d in _describe(op)]
    sql: list[str] = []
    if not up.is_empty():
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "preview.sqlite"
            shutil.copyfile(db_path, copy)
            sql = _execute(copy, up, record_sql=True)
    return MigrationPlan(
        operations=operations,
        python=render_python_code(up, render_as_batch=True) if not up.is_empty() else "pass",
        downgrade_python=render_python_code(script.downgrade_ops, render_as_batch=True)
        if not script.downgrade_ops.is_empty() else "pass",
        sql=sql, destructive=any(o["destructive"] for o in operations), empty=up.is_empty())


def _execute(db_path: Path, upgrade_ops: ops.UpgradeOps, record_sql: bool = False) -> list[str]:
    engine = make_engine(db_path, foreign_keys=False)
    statements: list[str] = []
    if record_sql:
        @event.listens_for(engine, "before_cursor_execute")
        def _rec(conn, cursor, statement, parameters, context, executemany):  # noqa: ANN001
            s = " ".join(statement.split())
            if not s.upper().startswith("PRAGMA") and "sqlite_master" not in s:
                statements.append(s)
    try:
        with engine.begin() as conn:
            operations = Operations(MigrationContext.configure(conn, opts={"render_as_batch": True}))
            for op in upgrade_ops.ops:
                _apply_op(operations, op)
    finally:
        engine.dispose()
    return statements


def _apply_op(operations: Operations, op: Any) -> None:
    if isinstance(op, ops.ModifyTableOps):
        with operations.batch_alter_table(op.table_name, recreate="auto",
                                          naming_convention=NAMING) as batch:
            for s in op.ops:
                if isinstance(s, ops.AddColumnOp):
                    batch.add_column(s.column)
                elif isinstance(s, ops.DropColumnOp):
                    batch.drop_column(s.column_name)
                elif isinstance(s, ops.AlterColumnOp):
                    kwargs: dict[str, Any] = {"existing_type": s.existing_type, "existing_nullable": s.existing_nullable}
                    if s.modify_type is not None:
                        kwargs["type_"] = s.modify_type
                    if s.modify_nullable is not None:
                        kwargs["nullable"] = s.modify_nullable
                    batch.alter_column(s.column_name, **kwargs)
                elif isinstance(s, ops.AddConstraintOp):
                    batch.add_constraint(s.to_constraint())
                elif isinstance(s, ops.DropConstraintOp):
                    batch.drop_constraint(s.constraint_name, type_=s.constraint_type)
                # index : non générés par ce modèle
    else:
        operations.invoke(op)


def apply_migration(db_path: Path, target: Schema) -> tuple[MigrationPlan, list[str]]:
    """Applique la migration sur la base réelle (après un nouvel aperçu). Retourne (plan, SQL exécuté)."""
    plan = plan_migration(db_path, target)
    if plan.empty:
        return plan, []
    metadata = build_metadata(target)
    engine = make_engine(db_path, foreign_keys=False)
    try:
        with engine.connect() as conn:
            up = _autogen(conn, metadata).upgrade_ops
    finally:
        engine.dispose()
    executed = _execute(db_path, up, record_sql=True)
    return plan, executed
