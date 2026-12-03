"""Compilateur SQL (dialecte SQLite) construit avec des expressions SQLGlot : aucune concaténation de texte,
valeurs liées par paramètres nommés `:p1 ...`, identifiants cités seulement s'ils l'exigent."""
from __future__ import annotations

from typing import Any

from sqlglot import exp
from sqlglot.dialects.sqlite import SQLite

from ..core.providers.relational import COMPARATORS, render_literal
from ..relational import plan as P
from ..schema.model import Schema
from .base import CompiledQuery, CompileError

_RESERVED = {k.upper() for k in SQLite.Tokenizer.KEYWORDS}


def ident(name: str) -> exp.Identifier:
    return exp.to_identifier(name, quoted=True if name.upper() in _RESERVED else None)


def _column(c: P.Col) -> exp.Column:
    return exp.Column(this=ident(c.column), table=ident(c.table))


def _day_end(col: P.Col, value: Any) -> Any:
    """Borne haute d'une date seule sur une colonne DATETIME : fin de journée (sinon le jour est exclu)."""
    if col.type == "DATETIME" and isinstance(value, str) and len(value) == 10:
        return value + " 23:59:59.999999"
    return value


class _Builder:
    def __init__(self) -> None:
        self.params: dict[str, Any] = {}

    def param(self, value: Any) -> exp.Placeholder:
        name = f"p{len(self.params) + 1}"
        self.params[name] = value
        return exp.Placeholder(this=name)

    def pred(self, p: P.Pred) -> exp.Expression:
        if isinstance(p, P.Compare):
            c = _column(p.col)
            if p.op == "IS_NULL":
                return exp.Is(this=c, expression=exp.Null())
            if p.op == "IS_NOT_NULL":
                return exp.Not(this=exp.Is(this=c, expression=exp.Null()))
            assert p.value is not None
            raw = p.value.value
            if p.op in ("CONTAINS", "STARTS_WITH", "ENDS_WITH"):  # motif LIKE construit ici, jamais par l'utilisateur
                raw = {"CONTAINS": "%{}%", "STARTS_WITH": "{}%", "ENDS_WITH": "%{}"}[p.op].format(raw)
            v = self.param(_day_end(p.col, raw) if p.op in ("LTE", "GT") else raw)
            cls = {"EQ": exp.EQ, "NEQ": exp.NEQ, "GT": exp.GT, "GTE": exp.GTE, "LT": exp.LT, "LTE": exp.LTE,
                   "LIKE": exp.Like, "CONTAINS": exp.Like, "STARTS_WITH": exp.Like, "ENDS_WITH": exp.Like}.get(p.op)
            if cls is None:
                raise CompileError(f"comparateur non pris en charge : {p.op}")
            return cls(this=c, expression=v)
        if isinstance(p, P.Between):
            return exp.Between(this=_column(p.col), low=self.param(p.low.value),
                               high=self.param(_day_end(p.col, p.high.value)))
        if isinstance(p, P.BetweenDates):  # semi-ouvert : début inclus, fin exclue
            c = _column(p.col)
            return exp.And(this=exp.GTE(this=c, expression=self.param(p.start.value)),
                           expression=exp.LT(this=c.copy(), expression=self.param(p.end.value)))
        if isinstance(p, P.InList):
            return exp.In(this=_column(p.col), expressions=[self.param(v.value) for v in p.values])
        if isinstance(p, P.And):
            return exp.And(this=self.wrap(p.left), expression=self.wrap(p.right))
        if isinstance(p, P.Or):
            return exp.Or(this=self.wrap(p.left), expression=self.wrap(p.right))
        if isinstance(p, P.Not):
            return exp.Not(this=exp.Paren(this=self.pred(p.operand)) if isinstance(p.operand, (P.And, P.Or))
                           else self.pred(p.operand))
        raise CompileError(f"prédicat non pris en charge : {type(p).__name__}")

    def wrap(self, p: P.Pred) -> exp.Expression:
        e = self.pred(p)
        return exp.Paren(this=e) if isinstance(p, (P.And, P.Or, P.BetweenDates)) else e


def _agg_expr(a: P.Agg) -> exp.Expression:
    return exp.Count(this=exp.Star()) if a.col is None else {
        "COUNT": exp.Count, "SUM": exp.Sum, "AVG": exp.Avg, "MIN": exp.Min, "MAX": exp.Max}[a.fn](this=_column(a.col))


def _flatten(rel: P.Rel) -> dict[str, Any]:
    """Aplati la chaîne Limit > Sort > Distinct > Project|Group > Filter* > Join*/Scan en clauses SQL."""
    parts: dict[str, Any] = {"filters": []}
    order = ["limit", "sort", "distinct", "select", "filter", "from"]
    stage = 0
    node: P.Rel = rel
    while True:
        if isinstance(node, P.Limit):
            kind = "limit"; key = "limit"
        elif isinstance(node, P.Sort):
            kind = "sort"; key = "sort"
        elif isinstance(node, P.Distinct):
            kind = "distinct"; key = "distinct"
        elif isinstance(node, (P.Project, P.Group)):
            kind = "select"; key = "select"
        elif isinstance(node, P.Filter):
            kind = "filter"; key = "filter"
        else:
            kind = "from"; key = "from"
        idx = order.index(kind)
        if idx < stage or (idx == stage and kind != "filter" and stage > 0 and idx != 0 and kind in parts):
            raise CompileError("enchaînement d'opérateurs non compilable en un seul bloc SELECT (sous-requête requise)")
        stage = idx
        if kind == "filter":
            parts["filters"].append(node.pred)  # type: ignore[union-attr]
        elif kind == "from":
            parts["from"] = node
            return parts
        else:
            if key in parts:
                raise CompileError(f"opérateur {key} répété")
            parts[key] = node
        node = node.source  # type: ignore[union-attr]


class SQLCompiler:
    name = "SQLite"
    target = "sql"

    def compile(self, ast: dict[str, Any], schema: Schema | None = None) -> CompiledQuery:
        return self.compile_plan(P.ast_to_plan(ast), schema)

    def compile_plan(self, rel: P.Rel, schema: Schema | None = None) -> CompiledQuery:
        b = _Builder()
        parts = _flatten(rel)
        base = parts["from"]
        # FROM / JOIN
        chain: list[P.Join] = []
        while isinstance(base, P.Join):
            chain.append(base)
            base = base.left
        if not isinstance(base, P.Scan):
            raise CompileError("la source doit être un SCAN éventuellement joint")
        select = exp.Select()
        sel = parts.get("select")
        if isinstance(sel, P.Project):
            names = [c.column for c in sel.cols]
            exprs: list[exp.Expression] = []
            for c in sel.cols:
                e: exp.Expression = _column(c)
                if names.count(c.column) > 1:
                    e = exp.alias_(e, exp.to_identifier(c.qualified, quoted=True))
                exprs.append(e)
            select = select.select(*exprs)
        elif isinstance(sel, P.Group):
            a = sel.agg
            fn = _agg_expr(a)
            if sel.key is None:
                select = select.select(exp.alias_(fn, ident(a.alias)))
            elif sel.show_agg:
                select = select.select(_column(sel.key), exp.alias_(fn, ident(a.alias)))
                select = select.group_by(_column(sel.key))
            else:
                select = select.select(_column(sel.key)).group_by(_column(sel.key))
        else:
            select = select.select(exp.Star())
        if "distinct" in parts:
            select.set("distinct", exp.Distinct())
        select = select.from_(exp.Table(this=ident(base.table)))
        for j in reversed(chain):
            lt, lc, rt, rc = j.on
            on = exp.EQ(this=exp.Column(this=ident(lc), table=ident(lt)), expression=exp.Column(this=ident(rc), table=ident(rt)))
            select = select.join(exp.Table(this=ident(j.table)), on=on, join_type="inner")
        if parts["filters"]:
            conds = [b.pred(p) for p in reversed(parts["filters"])]
            where: exp.Expression = conds[0]
            for c in conds[1:]:
                where = exp.And(this=exp.Paren(this=where) if isinstance(where, exp.Or) else where,
                                expression=exp.Paren(this=c) if isinstance(c, exp.Or) else c)
            select = select.where(where, copy=False)
        if "sort" in parts:
            s: P.Sort = parts["sort"]
            if s.col is None:
                if not isinstance(sel, P.Group):
                    raise CompileError("tri par agrégat sans regroupement")
                key: exp.Expression = _agg_expr(sel.agg)
            else:
                key = _column(s.col)
            select = select.order_by(exp.Ordered(this=key, desc=s.direction == "DESC"))
        if "limit" in parts:
            select = select.limit(b.param(parts["limit"].n))
        text = select.sql(dialect="sqlite")
        inlined = select.transform(
            lambda n: exp.Literal(this=render_literal(b.params[n.name]), is_string=False)
            if isinstance(n, exp.Placeholder) else n).sql(dialect="sqlite")
        columns = [c.to_dict() for c in P.output_schema(rel, schema)] if schema is not None else []
        return CompiledQuery("sql", text, b.params, inlined, columns)


_ = COMPARATORS  # noqa: F841  (comparateurs reconnus par le plan)
