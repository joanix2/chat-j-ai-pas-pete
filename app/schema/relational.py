"""Dérivation des métadonnées SQLAlchemy (modèle relationnel) depuis le métamodèle."""
from __future__ import annotations

from sqlalchemy import (Boolean, Column, Date, DateTime, Float, ForeignKeyConstraint, Integer, MetaData, Table, Text,
                        UniqueConstraint)
from sqlalchemy.types import TypeEngine

from .model import Schema

# Convention de nommage : contraintes déterministes, indispensables à Alembic (diff + SQLite batch).
NAMING = {
    "ix": "ix_%(table_name)s_%(column_0_name)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

SQL_TYPES: dict[str, type[TypeEngine]] = {
    "INTEGER": Integer, "FLOAT": Float, "TEXT": Text, "BOOLEAN": Boolean, "DATE": Date, "DATETIME": DateTime,
}


def build_metadata(schema: Schema) -> MetaData:
    """MetaData SQLAlchemy du schéma. Lève ValueError si le schéma est invalide."""
    errors = [d.message for d in schema.validate_schema() if d.severity == "error"]
    if errors:
        raise ValueError("; ".join(errors))
    md = MetaData(naming_convention=NAMING)
    for e in schema.entities:
        columns = []
        for a in e.attributes:
            columns.append(Column(a.name, SQL_TYPES[a.type](), primary_key=a.primary_key,
                                  nullable=False if a.primary_key else a.nullable,
                                  unique=a.unique or None,
                                  server_default=None if a.default is None else _default(a.default)))
        extra = [ForeignKeyConstraint([r.source_attribute], [f"{r.target}.{r.target_attribute}"],
                                      ondelete=None if r.on_delete == "NO ACTION" else r.on_delete)
                 for r in schema.relationships if r.source == e.name]
        # `one_to_one` : unicité de la clé étrangère
        extra += [UniqueConstraint(r.source_attribute) for r in schema.relationships
                  if r.source == e.name and r.kind == "one_to_one"
                  and not (e.attribute(r.source_attribute) and e.attribute(r.source_attribute).unique)]
        Table(e.name, md, *columns, *extra)
    return md


def _default(value: object):
    from sqlalchemy import text
    if isinstance(value, bool):
        return text("1" if value else "0")
    if isinstance(value, (int, float)):
        return text(str(value))
    return text("'" + str(value).replace("'", "''") + "'")
