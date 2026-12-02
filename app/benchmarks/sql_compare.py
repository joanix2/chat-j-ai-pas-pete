"""Comparaison structurelle de deux requêtes SQL (gold / prédite) : faits normalisés, liaison au schéma, taxonomie.

Les faits sont extraits avec SQLGlot ; les alias de tables sont résolus et tous les noms passés en minuscules.
La taxonomie classe un échec par la *première* composante qui diffère, dans un ordre fixe qui suit le pipeline :

    unsupported_by_dsl -> no_program -> execution_error -> tables -> joins -> select -> aggregation -> where_columns
    -> where_operators -> where_values -> group_by -> order_limit -> distinct -> result_only

`result_only` : toutes les composantes coïncident mais le résultat diffère (souvent une valeur mal normalisée ou une
différence de casse / de format) ; `equivalent_other` : composantes différentes mais même résultat (requêtes
sémantiquement équivalentes sur la base, qui ne comptent pas comme erreur).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import sqlglot
from sqlglot import exp

_AGG = {exp.Count: "count", exp.Sum: "sum", exp.Avg: "avg", exp.Min: "min", exp.Max: "max"}
_CMP = {exp.EQ: "=", exp.NEQ: "!=", exp.GT: ">", exp.GTE: ">=", exp.LT: "<", exp.LTE: "<=", exp.Like: "like",
        exp.Between: "between", exp.In: "in"}

ORDER = ("tables", "joins", "select", "aggregation", "where_columns", "where_operators", "where_values", "group_by",
         "order_limit", "distinct")


@dataclass
class SqlFacts:
    ok: bool = True
    error: str = ""
    tables: set[str] = field(default_factory=set)
    joins: set[frozenset[str]] = field(default_factory=set)
    select: list[str] = field(default_factory=list)
    aggregation: set[str] = field(default_factory=set)
    where_columns: set[str] = field(default_factory=set)
    where_operators: list[str] = field(default_factory=list)
    where_values: set[str] = field(default_factory=set)
    group_by: set[str] = field(default_factory=set)
    order_limit: tuple = ()
    distinct: bool = False
    columns: set[str] = field(default_factory=set)   # toutes les colonnes citées (liaison au schéma)
    nested: bool = False

    def view(self) -> dict[str, Any]:
        d = asdict(self)
        return {k: sorted(map(str, v)) if isinstance(v, (set, frozenset)) else v for k, v in d.items()}


def _norm_value(v: exp.Expression) -> str:
    if isinstance(v, exp.Literal):
        s = v.this
        try:
            f = float(s)
            return str(int(f)) if f.is_integer() else str(f)
        except ValueError:
            return s.strip("%").lower()
    if isinstance(v, exp.Column) and v.this.args.get("quoted") and not v.table:
        return v.name.strip("%").lower()
    if isinstance(v, exp.Neg):
        return "-" + _norm_value(v.this)
    return v.sql().lower()


def facts(sql: str, single_table_hint: str | None = None) -> SqlFacts:
    f = SqlFacts()
    if not sql:
        return SqlFacts(ok=False, error="empty")
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception as e:  # noqa: BLE001
        return SqlFacts(ok=False, error=str(e).splitlines()[0][:200])
    sel = tree if isinstance(tree, exp.Select) else tree.find(exp.Select)
    if sel is None:
        return SqlFacts(ok=False, error="not a select")
    f.nested = len(list(tree.find_all(exp.Select))) > 1
    aliases: dict[str, str] = {}
    own_tables = [t for t in sel.find_all(exp.Table) if t.find_ancestor(exp.Select) is sel]
    for t in own_tables:
        f.tables.add(t.name.lower())
        if t.alias:
            aliases[t.alias.lower()] = t.name.lower()
    only = next(iter(f.tables)) if len(f.tables) == 1 else (single_table_hint or "")

    def col(c: exp.Column) -> str:
        t = c.table.lower()
        return f"{aliases.get(t, t) or only}.{c.name.lower()}"

    for c in sel.find_all(exp.Column):
        if c.find_ancestor(exp.Select) is sel and not (c.this.args.get("quoted") and not c.table
                                                        and c.find_ancestor(exp.Where)):
            f.columns.add(col(c))
    for j in sel.args.get("joins") or []:
        on = j.args.get("on")
        if on is not None:
            for eq in on.find_all(exp.EQ):
                if isinstance(eq.this, exp.Column) and isinstance(eq.expression, exp.Column):
                    f.joins.add(frozenset({col(eq.this), col(eq.expression)}))
    for e in sel.expressions:
        inner = e.this if isinstance(e, exp.Alias) else e
        if isinstance(inner, exp.Star) or (isinstance(inner, exp.Column) and isinstance(inner.this, exp.Star)):
            f.select.append("*")
        elif isinstance(inner, exp.Column):
            f.select.append(col(inner))
        elif type(inner) in _AGG:
            arg = inner.this
            dist = isinstance(arg, exp.Distinct)
            if dist:
                arg = arg.expressions[0] if arg.expressions else arg
            a = "*" if isinstance(arg, exp.Star) else (col(arg) if isinstance(arg, exp.Column) else arg.sql().lower())
            name = f"{_AGG[type(inner)]}({'distinct ' if dist else ''}{a})"
            f.select.append(name)
            f.aggregation.add(_AGG[type(inner)])
        else:
            f.select.append(inner.sql().lower())
    f.select.sort()
    where = sel.args.get("where")
    if where is not None:
        for node in where.find_all(*_CMP):
            if node.find_ancestor(exp.Select) is not sel:
                continue
            f.where_operators.append(_CMP[type(node)])
            if isinstance(node.this, exp.Column):
                f.where_columns.add(col(node.this))
            for k in ("expression", "low", "high"):
                v = node.args.get(k)
                if v is not None and not isinstance(v, (exp.Select, exp.Subquery)) and not (
                        isinstance(v, exp.Column) and not v.this.args.get("quoted")):
                    f.where_values.add(_norm_value(v))
            for v in node.args.get("expressions") or []:
                f.where_values.add(_norm_value(v))
        f.where_operators.sort()
    if sel.args.get("group"):
        f.group_by = {col(k) if isinstance(k, exp.Column) else k.sql().lower() for k in sel.args["group"].expressions}
    order = sel.args.get("order")
    lim = sel.args.get("limit")
    f.order_limit = (tuple((o.this.sql().lower(), bool(o.args.get("desc"))) for o in order.expressions) if order else (),
                     lim.expression.sql() if lim is not None and lim.expression is not None else None)
    f.distinct = sel.args.get("distinct") is not None
    return f


def first_divergence(pred: SqlFacts, gold: SqlFacts) -> str | None:
    for k in ORDER:
        a, b = getattr(pred, k), getattr(gold, k)
        if k == "order_limit":
            # l'expression triée dépend des alias : on compare la présence, la direction et la limite
            a = (tuple(d for _, d in a[0]), a[1])
            b = (tuple(d for _, d in b[0]), b[1])
        if a != b:
            return k
    return None


def categorize(*, tier_supported: bool, has_program: bool, exec_error: bool, correct: bool, pred: SqlFacts,
               gold: SqlFacts) -> str:
    """Catégorie d'erreur d'un exemple (ou `correct` / `equivalent_other`)."""
    div = first_divergence(pred, gold) if has_program and pred.ok else None
    if correct:
        return "correct" if div is None else "equivalent_other"
    if not tier_supported:
        return "unsupported_by_dsl"
    if not has_program:
        return "no_program"
    if exec_error:
        return "execution_error"
    return div or "result_only"


def linking(pred_links: set[str], gold: SqlFacts) -> dict[str, float | None]:
    """Schema Linking : rappel/précision des tables et colonnes gold parmi les éléments reliés par la sémantique."""
    ref = {c for c in gold.columns if not c.endswith(".*")} | gold.tables
    if not ref:
        return {"recall": None, "precision": None}
    hit = len(ref & pred_links)
    return {"recall": hit / len(ref), "precision": hit / len(pred_links) if pred_links else None}
