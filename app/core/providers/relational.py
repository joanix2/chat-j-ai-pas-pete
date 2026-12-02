"""Fournisseurs relationnels : extension du noyau générique (schéma, opérateurs, valeurs).

Sources attendues dans le contexte : `schema` (métamodèle `Schema`) et, optionnellement,
`database` (objet exposant `sample_values(table, column, limit) -> list`). Aucun nom de table ou
d'attribut n'est écrit ici : tout provient de la source.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from ...schema.model import DATA_TYPES, NUMERIC_TYPES
from .base import Candidate, ProviderContext, ProviderError, ref_name
from .registry import ProviderRegistry

COMPARABLE = frozenset({"INTEGER", "FLOAT", "DATE", "DATETIME", "TEXT"})

# nom -> (arité, symbole SQL, types acceptés ou None = tous)
COMPARATORS: dict[str, tuple[int, str, frozenset[str] | None]] = {
    "EQ": (2, "=", None),
    "NEQ": (2, "<>", None),
    "GT": (2, ">", COMPARABLE),
    "GTE": (2, ">=", COMPARABLE),
    "LT": (2, "<", COMPARABLE),
    "LTE": (2, "<=", COMPARABLE),
    "LIKE": (2, "LIKE", frozenset({"TEXT"})),
    # motifs construits par le compilateur à partir de la valeur (jokers % ajoutés, valeur sans jokers)
    "CONTAINS": (2, "LIKE", frozenset({"TEXT"})),
    "STARTS_WITH": (2, "LIKE", frozenset({"TEXT"})),
    "ENDS_WITH": (2, "LIKE", frozenset({"TEXT"})),
    "IS_NULL": (1, "IS NULL", None),
    "IS_NOT_NULL": (1, "IS NOT NULL", None),
}
AGGREGATES: dict[str, frozenset[str] | None] = {
    "COUNT": None,
    "SUM": NUMERIC_TYPES,
    "AVG": NUMERIC_TYPES,
    "MIN": COMPARABLE,
    "MAX": COMPARABLE,
}

# Valeurs de repli (aucune base disponible), déterministes
FALLBACK_VALUES: dict[str, list[Any]] = {
    "INTEGER": [0, 1, 10, 100],
    "FLOAT": [0.0, 1.5, 10.0, 100.0],
    "TEXT": ["A", "Paris", "France"],
    "BOOLEAN": [True, False],
    "DATE": ["2024-01-01", "2024-06-15"],
    "DATETIME": ["2024-01-01 00:00:00", "2024-06-15 12:00:00"],
}


def render_literal(value: Any) -> str:
    """Littéral DSL/SQL d'une valeur Python."""
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, (dt.date, dt.datetime)):
        value = value.isoformat(sep=" ") if isinstance(value, dt.datetime) else value.isoformat()
    return "'" + str(value).replace("'", "''") + "'"


def _schema(ctx: ProviderContext):
    return ctx.source("schema")


def _table_arg(ctx: ProviderContext, arg: Any):
    name = ref_name(arg)
    entity = _schema(ctx).entity(name)
    if entity is None:
        raise ProviderError(f"table inconnue « {name} »")
    return entity


def attribute_candidate(table: str, a: Any, fk: bool = False) -> Candidate:
    return Candidate(
        id=f"attr:{table}.{a.name}", name=a.name, kind="attribute", type=a.type,
        description=a.description or f"{table}.{a.name} ({a.type})",
        metadata={"table": table, "column": a.name, "nullable": a.nullable, "primary_key": a.primary_key,
                  "foreign_key": fk, "qualified": f"{table}.{a.name}",
                  "semantic_type": getattr(a, "semantic_type", None), "unit": getattr(a, "unit", None)})


@dataclass
class FnProvider:
    path: str
    params: tuple[str, ...]
    description: str
    fn: Callable[[ProviderContext, Sequence[Any]], list[Candidate]]

    def resolve(self, context: ProviderContext, arguments: Sequence[Any]) -> list[Candidate]:
        return self.fn(context, arguments)


def _tables(ctx: ProviderContext, _: Sequence[Any]) -> list[Candidate]:
    return [Candidate(id=f"table:{e.name}", name=e.name, kind="table", type="RELATION",
                      description=e.description or f"Table {e.name}",
                      metadata={"columns": len(e.attributes)})
            for e in _schema(ctx).entities]


def _attributes(ctx: ProviderContext, args: Sequence[Any]) -> list[Candidate]:
    table = _table_arg(ctx, args[0])
    schema = _schema(ctx)
    fks = {r.source_attribute for r in schema.relationships if r.source == table.name}
    return [attribute_candidate(table.name, a, a.name in fks) for a in table.attributes]


def _attributes_of(ctx: ProviderContext, args: Sequence[Any]) -> list[Candidate]:
    wanted = ref_name(args[1])
    return [c for c in _attributes(ctx, args[:1]) if c.type == wanted]


def _numeric_attributes(ctx: ProviderContext, args: Sequence[Any]) -> list[Candidate]:
    return [c for c in _attributes(ctx, args) if c.type in NUMERIC_TYPES]


def _relationships(ctx: ProviderContext, args: Sequence[Any]) -> list[Candidate]:
    """Relations de la table donnée, orientées : `from` = table donnée, `to` = table voisine."""
    table = _table_arg(ctx, args[0]).name
    out = []
    for r in _schema(ctx).relationships_of(table):
        if r.source == table:
            frm, fa, to, ta, direction = r.source, r.source_attribute, r.target, r.target_attribute, "reference"
        else:
            frm, fa, to, ta, direction = r.target, r.target_attribute, r.source, r.source_attribute, "referenced_by"
        out.append(Candidate(
            id=f"rel:{r.source}.{r.source_attribute}->{r.target}.{r.target_attribute}@{table}",
            name=f"{to}", kind="relationship", type="RELATION", description=r.description or r.label,
            metadata={"from_table": frm, "from_column": fa, "to_table": to, "to_column": ta,
                      "direction": direction, "relationship": r.label}))
    return out


def _types(ctx: ProviderContext, _: Sequence[Any]) -> list[Candidate]:
    return [Candidate(id=f"type:{t}", name=t, kind="type", type=t, description=f"Type {t}") for t in DATA_TYPES]


def _compatible_operators(ctx: ProviderContext, args: Sequence[Any]) -> list[Candidate]:
    dtype = ref_name(args[0])
    return [Candidate(id=f"op:{n}", name=n, kind="comparator", type="BOOLEAN",
                      description=f"{n} ({sym})", metadata={"arity": arity, "symbol": sym})
            for n, (arity, sym, types) in COMPARATORS.items() if types is None or dtype in types]


def _binary_operators(ctx: ProviderContext, args: Sequence[Any]) -> list[Candidate]:
    return [c for c in _compatible_operators(ctx, args) if c.metadata["arity"] == 2]


def _aggregates(ctx: ProviderContext, args: Sequence[Any]) -> list[Candidate]:
    dtype = ref_name(args[0])
    return [Candidate(id=f"agg:{n}", name=n, kind="aggregate", type="FLOAT" if n == "AVG" else
                      ("INTEGER" if n == "COUNT" else dtype), description=f"Agrégat {n}")
            for n, types in AGGREGATES.items() if types is None or dtype in types]


def _values(ctx: ProviderContext, args: Sequence[Any]) -> list[Candidate]:
    attr = args[0]
    if not isinstance(attr, Candidate) or attr.kind != "attribute":
        raise ProviderError("@database.values attend un attribut")
    table, column = attr.metadata["table"], attr.metadata["column"]
    values: list[Any] = []
    db = ctx.sources.get("database")
    if db is not None:
        values = list(db.sample_values(table, column, ctx.limit))
    from_db = bool(values)
    if not values:
        values = FALLBACK_VALUES.get(attr.type or "TEXT", [])
    seen: set[str] = set()
    out = []
    for v in values:
        lit = render_literal(v)
        if lit in seen:
            continue
        seen.add(lit)
        out.append(Candidate(id=f"val:{attr.type}:{lit}", name=lit, kind="value", type=attr.type,
                             description="valeur observée" if from_db else "valeur de repli",
                             metadata={"value": v if isinstance(v, (int, float, str, bool)) else str(v),
                                       "source": "database" if from_db else "fallback"}))
    return out


def _like_patterns(ctx: ProviderContext, args: Sequence[Any]) -> list[Candidate]:
    return [c for c in (Candidate(id=f"val:TEXT:'{p}'", name=f"'{p}'", kind="value", type="TEXT",
                                  metadata={"value": p}) for p in ("%a%", "A%", "%e"))]


def _directions(ctx: ProviderContext, args: Sequence[Any]) -> list[Candidate]:
    return [Candidate(id=f"dir:{d}", name=d, kind="direction", description="Tri " + d) for d in ("ASC", "DESC")]


def _limits(ctx: ProviderContext, args: Sequence[Any]) -> list[Candidate]:
    return [Candidate(id=f"limit:{n}", name=str(n), kind="value", type="INTEGER", metadata={"value": n})
            for n in (1, 5, 10, 100)]


# -- sources relationnelles (calculs purs à un candidat, composés par la grammaire) --------------

def _source(tables: list[str], joins: list[dict[str, Any]]) -> Candidate:
    return Candidate(id="src:" + "+".join(tables), name=" JOIN ".join(tables), kind="source", type="RELATION",
                     text="", description="Relation : " + ", ".join(tables),
                     metadata={"tables": tables, "joins": joins})


def _scan(ctx: ProviderContext, args: Sequence[Any]) -> list[Candidate]:
    table = _table_arg(ctx, args[0]).name
    return [_source([table], [])]


def _src_tables(src: Any) -> list[str]:
    if not isinstance(src, Candidate) or src.kind != "source":
        raise ProviderError("une relation (source) est attendue")
    return list(src.metadata["tables"])


def _neighbors(ctx: ProviderContext, args: Sequence[Any]) -> list[Candidate]:
    """Tables reliées (clé étrangère) à une table de la relation et pas encore présentes."""
    tables = _src_tables(args[0])
    schema = _schema(ctx)
    seen: list[str] = []
    for r in schema.relationships:
        for a, b in ((r.source, r.target), (r.target, r.source)):
            if a in tables and b not in tables and b not in seen:
                seen.append(b)
    return [Candidate(id=f"table:{n}", name=n, kind="table", type="RELATION", description=f"Table voisine {n}")
            for n in sorted(seen, key=lambda n: schema.table_names.index(n))]


def _join_on(ctx: ProviderContext, args: Sequence[Any]) -> list[Candidate]:
    tables = _src_tables(args[0])
    new = ref_name(args[1])
    out = []
    for r in _schema(ctx).relationships:
        for l, lc, rt, rc in ((r.source, r.source_attribute, r.target, r.target_attribute),
                              (r.target, r.target_attribute, r.source, r.source_attribute)):
            if l in tables and rt == new:
                out.append(Candidate(
                    id=f"on:{l}.{lc}={rt}.{rc}", name=f"{l}.{lc} = {rt}.{rc}", kind="join_condition", type="BOOLEAN",
                    text=f"EQ({l}.{lc}, {rt}.{rc})", description=r.label,
                    metadata={"left_table": l, "left_column": lc, "right_table": rt, "right_column": rc,
                              "relationship": r.label}))
    return out


def _join(ctx: ProviderContext, args: Sequence[Any]) -> list[Candidate]:
    src, on = args
    tables = _src_tables(src)
    return [_source(tables + [on.metadata["right_table"]], list(src.metadata["joins"]) + [dict(on.metadata)])]


def _columns(ctx: ProviderContext, args: Sequence[Any]) -> list[Candidate]:
    """Colonnes (qualifiées `Table.col`) de toutes les tables d'une relation."""
    schema = _schema(ctx)
    out = []
    for t in _src_tables(args[0]):
        entity = schema.entity(t)
        if entity is None:
            raise ProviderError(f"table inconnue « {t} »")
        fks = {r.source_attribute for r in schema.relationships if r.source == t}
        for a in entity.attributes:
            c = attribute_candidate(t, a, a.name in fks)
            out.append(Candidate(c.id, c.name, c.kind, c.type, c.metadata, c.description, text=f"{t}.{a.name}"))
    return out


def _orderable_columns(ctx: ProviderContext, args: Sequence[Any]) -> list[Candidate]:
    return [c for c in _columns(ctx, args) if c.type in COMPARABLE]


def _unary_operators(ctx: ProviderContext, args: Sequence[Any]) -> list[Candidate]:
    return [c for c in _compatible_operators(ctx, args) if c.metadata["arity"] == 1]


def register_relational(registry: ProviderRegistry) -> None:
    for p in (
        FnProvider("schema.columns", ("table",), "Colonnes qualifiées d'une table", lambda c, a: [
            Candidate(x.id, x.name, x.kind, x.type, x.metadata, x.description, text=x.metadata["qualified"])
            for x in _attributes(c, a)]),
        FnProvider("relational.scan", ("table",), "Relation formée d'une table", _scan),
        FnProvider("relational.neighbors", ("source",), "Tables voisines d'une relation", _neighbors),
        FnProvider("relational.join_on", ("source", "table"), "Conditions de jointure vers une table", _join_on),
        FnProvider("relational.join", ("source", "condition"), "Relation jointe", _join),
        FnProvider("relational.columns", ("source",), "Colonnes d'une relation", _columns),
        FnProvider("relational.orderable_columns", ("source",), "Colonnes ordonnables d'une relation",
                   _orderable_columns),
        FnProvider("operators.unary", ("type",), "Comparateurs unaires applicables à un type", _unary_operators),
    ):
        registry.register(p)
    _register_base(registry)


def _register_base(registry: ProviderRegistry) -> None:
    for p in (
        FnProvider("schema.tables", (), "Tables du schéma", _tables),
        FnProvider("schema.attributes", ("table",), "Attributs d'une table", _attributes),
        FnProvider("schema.attributes_of", ("table", "type"), "Attributs d'une table ayant un type donné", _attributes_of),
        FnProvider("schema.numeric_attributes", ("table",), "Attributs numériques d'une table", _numeric_attributes),
        FnProvider("schema.relationships", ("table",), "Relations (clés étrangères) d'une table", _relationships),
        FnProvider("schema.types", (), "Types de données", _types),
        FnProvider("operators.compatible", ("type",), "Comparateurs applicables à un type", _compatible_operators),
        FnProvider("operators.binary", ("type",), "Comparateurs binaires applicables à un type", _binary_operators),
        FnProvider("operators.aggregates", ("type",), "Fonctions d'agrégation applicables à un type", _aggregates),
        FnProvider("operators.directions", (), "Sens de tri", _directions),
        FnProvider("operators.limits", (), "Valeurs de LIMIT", _limits),
        FnProvider("database.values", ("attribute",), "Valeurs d'un attribut (base, sinon repli par type)", _values),
        FnProvider("database.patterns", ("attribute",), "Motifs LIKE", _like_patterns),
    ):
        registry.register(p)
