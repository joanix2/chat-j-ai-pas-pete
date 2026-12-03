"""Rendus d'un AST *réellement produit* : programme DSL lisible et reformulation en français.

Les deux rendus sont des fonctions déterministes du plan relationnel (ou de l'AST arithmétique) : ils ne sont
jamais générés indépendamment de la dérivation. Conventions du DSL :

- `BetweenDates(col, début, fin)` : intervalle semi-ouvert, **début inclus, fin exclue** (`début <= col < fin`) ;
- `Between(col, a, b)` : bornes incluses (SQL `BETWEEN`) ;
- `Aggregate(rel, Count(*))` : agrégat global ; `GroupBy(rel, clé, agrégat)` : agrégat par clé.
"""
from __future__ import annotations

from typing import Any

from ..schema.model import Schema
from . import plan as P

CMP_NAMES = {"EQ": "Equal", "NEQ": "NotEqual", "GT": "GreaterThan", "GTE": "GreaterEqual", "LT": "LessThan",
             "LTE": "LessEqual", "LIKE": "Like", "IS_NULL": "IsNull", "IS_NOT_NULL": "IsNotNull",
             "CONTAINS": "Contains", "STARTS_WITH": "StartsWith", "ENDS_WITH": "EndsWith"}
AGG_NAMES = {"COUNT": "Count", "SUM": "Sum", "AVG": "Avg", "MIN": "Min", "MAX": "Max"}
ARITH_NAMES = {"ADD": "Add", "SUB": "Subtract", "MUL": "Multiply", "DIV": "Divide"}


# -- DSL ---------------------------------------------------------------------------------------------------------
def _lit(v: Any) -> str:
    if v is None:
        return "NULL"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    return '"' + str(v).replace("\\", "\\\\").replace('"', '\\"') + '"'


def _col(c: P.Col) -> str:
    return c.qualified


def _call(name: str, args: list[str]) -> str:
    """`Nom(a, b)` sur une ligne si court, sinon un argument par ligne, indenté de 4 espaces."""
    flat = f"{name}({', '.join(args)})"
    if len(flat) <= 72 and "\n" not in flat:
        return flat
    inner = ",\n".join("    " + a.replace("\n", "\n    ") for a in args)
    return f"{name}(\n{inner}\n)"


def _pred_dsl(p: P.Pred) -> str:
    if isinstance(p, P.Compare):
        args = [_col(p.col)] + ([] if p.value is None else [_lit(p.value.value)])
        return _call(CMP_NAMES.get(p.op, p.op), args)
    if isinstance(p, P.BetweenDates):
        return _call("BetweenDates", [_col(p.col), _lit(p.start.value), _lit(p.end.value)])
    if isinstance(p, P.Between):
        return _call("Between", [_col(p.col), _lit(p.low.value), _lit(p.high.value)])
    if isinstance(p, P.InList):
        return _call("In", [_col(p.col), "[" + ", ".join(_lit(v.value) for v in p.values) + "]"])
    if isinstance(p, (P.And, P.Or)):
        return _call(type(p).__name__, [_pred_dsl(p.left), _pred_dsl(p.right)])
    if isinstance(p, P.Not):
        return _call("Not", [_pred_dsl(p.operand)])
    raise TypeError(type(p).__name__)


def _agg_dsl(a: P.Agg) -> str:
    return f"{AGG_NAMES.get(a.fn, a.fn)}({'*' if a.col is None else _col(a.col)})"


def rel_dsl(r: P.Rel) -> str:
    if isinstance(r, P.Scan):
        return f"Scan({r.table})"
    if isinstance(r, P.Join):
        lt, lc, rt, rc = r.on
        return _call("Join", [rel_dsl(r.left), f"Scan({r.table})", f"Equal({lt}.{lc}, {rt}.{rc})"])
    if isinstance(r, P.Filter):
        return _call("Filter", [rel_dsl(r.source), _pred_dsl(r.pred)])
    if isinstance(r, P.Project):
        return _call("Project", [rel_dsl(r.source), "[" + ", ".join(map(_col, r.cols)) + "]"])
    if isinstance(r, P.Group):
        if r.key is None:
            return _call("Aggregate", [rel_dsl(r.source), _agg_dsl(r.agg)])
        return _call("GroupBy", [rel_dsl(r.source), _col(r.key), _agg_dsl(r.agg)])
    if isinstance(r, P.Sort):
        if r.col is None and isinstance(r.source, P.Group):
            g = r.source
            return _call("RankGroups", [rel_dsl(g.source), _col(g.key), _agg_dsl(g.agg), r.direction])
        return _call("Sort", [rel_dsl(r.source), _col(r.col), r.direction])
    if isinstance(r, P.Limit):
        return _call("Limit", [rel_dsl(r.source), str(r.n)])
    if isinstance(r, P.Distinct):
        return _call("Distinct", [rel_dsl(r.source)])
    raise TypeError(type(r).__name__)


# -- reformulation -------------------------------------------------------------------------------------------------
class _Labels:
    def __init__(self, schema: Schema | None):
        self.schema = schema

    def table(self, name: str) -> str:
        e = self.schema.entity(name) if self.schema else None
        return _lower((e.display_name or name) if e else name)

    def attr(self, c: P.Col) -> str:
        e = self.schema.entity(c.table) if self.schema else None
        a = e.attribute(c.column) if e else None
        if a is None:
            return c.column
        return _lower(a.display_name or (a.aliases[0] if a.aliases else a.name))

    def unit(self, c: P.Col) -> str:
        e = self.schema.entity(c.table) if self.schema else None
        a = e.attribute(c.column) if e else None
        if a is None:
            return ""
        if a.unit.upper() in ("EUR", "€") or a.semantic_type.upper() == "MONEY":
            return " €" if a.unit.upper() in ("EUR", "€", "") else f" {a.unit}"
        return f" {a.unit}" if a.unit else ""

    def role(self, on: tuple[str, str, str, str]) -> str | None:
        if not self.schema:
            return None
        lt, lc, rt, rc = on
        for r in self.schema.relationships:
            if {(r.source, r.source_attribute), (r.target, r.target_attribute)} == {(lt, lc), (rt, rc)} and r.role:
                return r.role
        return None


def _lower(label: str) -> str:
    """Libellé intégré dans une phrase : « Date de commande » -> « date de commande » (sigles conservés)."""
    return label[:1].lower() + label[1:] if label[:2].isupper() is False and label[:1].isupper() else label


def _value(v: Any, unit: str = "") -> str:
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    if isinstance(v, (int, float)):
        return f"{v}{unit}"
    return f"« {v} »"


def _pred_fr(p: P.Pred, L: _Labels) -> str:
    if isinstance(p, P.Compare):
        a = L.attr(p.col)
        v = _value(p.value.value, L.unit(p.col)) if p.value is not None else ""
        if p.op in ("LIKE", "CONTAINS") and p.value is not None:
            return f"{a} contient « {str(p.value.value).strip('%')} »"
        if p.op == "STARTS_WITH" and p.value is not None:
            return f"{a} commence par « {p.value.value} »"
        if p.op == "ENDS_WITH" and p.value is not None:
            return f"{a} se termine par « {p.value.value} »"
        return {"EQ": f"{a} est {v}", "NEQ": f"{a} est différent de {v}", "GT": f"{a} dépasse {v}",
                "GTE": f"{a} est au moins {v}", "LT": f"{a} est inférieur à {v}", "LTE": f"{a} est au plus {v}",
                "IS_NULL": f"{a} n'est pas renseigné", "IS_NOT_NULL": f"{a} est renseigné"}.get(p.op, f"{a} {p.op} {v}")
    if isinstance(p, P.BetweenDates):
        return (f"{L.attr(p.col)} est comprise entre le {p.start.value} inclus et le {p.end.value} exclu")
    if isinstance(p, P.Between):
        return (f"{L.attr(p.col)} est entre {_value(p.low.value, L.unit(p.col))} et "
                f"{_value(p.high.value, L.unit(p.col))} (bornes incluses)")
    if isinstance(p, P.InList):
        return f"{L.attr(p.col)} vaut " + " ou ".join(_value(v.value) for v in p.values)
    if isinstance(p, P.And):
        return f"{_pred_fr(p.left, L)} et {_pred_fr(p.right, L)}"
    if isinstance(p, P.Or):
        return f"{_pred_fr(p.left, L)} ou {_pred_fr(p.right, L)}"
    if isinstance(p, P.Not):
        return f"il est faux que {_pred_fr(p.operand, L)}"
    raise TypeError(type(p).__name__)


def _source_fr(r: P.Rel, L: _Labels) -> str:
    """Groupe nominal décrivant les lignes : « les commandes (reliées à leur acheteur) dont ... »."""
    if isinstance(r, P.Scan):
        return f"les {L.table(r.table)}"
    if isinstance(r, P.Join):
        role = L.role(r.on)
        return f"{_source_fr(r.left, L)}, reliées à leur {role or L.table(r.table)} ({L.table(r.table)})"
    if isinstance(r, P.Filter):
        inner = r.source
        preds = [r.pred]
        while isinstance(inner, P.Filter):
            preds.append(inner.pred)
            inner = inner.source
        return f"{_source_fr(inner, L)} dont " + " et dont ".join(_pred_fr(p, L) for p in reversed(preds))
    return _main_fr(r, L)


def _agg_fr(a: P.Agg, L: _Labels) -> str:
    if a.col is None:
        return "le nombre"
    noun = {"COUNT": "le nombre de valeurs de", "SUM": "la somme de", "AVG": "la moyenne de", "MIN": "le minimum de",
            "MAX": "le maximum de"}[a.fn]
    return f"{noun} {L.attr(a.col)}"


def _main_fr(r: P.Rel, L: _Labels) -> str:
    if isinstance(r, P.Limit):
        return f"{_main_fr(r.source, L)}, limité aux {r.n} premières lignes"
    if isinstance(r, P.Sort):
        order = "décroissant" if r.direction == "DESC" else "croissant"
        if r.col is None and isinstance(r.source, P.Group) and r.source.key is not None:
            g = r.source
            return (f"Afficher {L.attr(g.key)} pour {_source_fr(g.source, L)}, classés par {_agg_fr(g.agg, L)} "
                    f"{order}")
        return f"{_main_fr(r.source, L)}, triés par {L.attr(r.col)} {order}"
    if isinstance(r, P.Distinct):
        return f"{_main_fr(r.source, L)}, sans doublons"
    if isinstance(r, P.Project):
        cols = ", ".join(L.attr(c) for c in r.cols)
        return f"Afficher {cols} pour {_source_fr(r.source, L)}"
    if isinstance(r, P.Group):
        if r.key is None and r.agg.col is None:
            return f"Compter {_source_fr(r.source, L)}"
        what = _agg_fr(r.agg, L)
        if r.key is None:
            return f"Calculer {what} pour {_source_fr(r.source, L)}"
        return f"Calculer {what} par {L.attr(r.key)} pour {_source_fr(r.source, L)}"
    return f"Rechercher {_source_fr(r, L)}"


def describe_relational(ast: dict[str, Any], schema: Schema | None) -> dict[str, Any]:
    """`{dsl, reformulation}` d'un AST relationnel ; lève `AstError` si l'AST n'est pas un plan valide."""
    rel = P.ast_to_plan(ast)
    text = _main_fr(rel, _Labels(schema)).strip()
    return {"dsl": rel_dsl(rel), "reformulation": text[0].upper() + text[1:] + "."}


def describe_arithmetic(ast: dict[str, Any]) -> dict[str, Any]:
    kids = ast.get("children") or []

    def val(n: dict[str, Any]) -> Any:
        return ((n.get("candidate") or {}).get("metadata") or {}).get("value", n.get("value"))

    if ast.get("type") == "Literal" and kids:
        return {"dsl": f"Literal({_lit(val(kids[0]))})", "reformulation": f"Donner la valeur {val(kids[0])}."}
    if ast.get("type") == "BinOp" and len(kids) == 3:
        op = (kids[1].get("candidate") or {}).get("name", "")
        verb = {"ADD": "Additionner", "SUB": "Soustraire", "MUL": "Multiplier", "DIV": "Diviser"}.get(op, "Calculer")
        link = {"ADD": "et", "SUB": "moins", "MUL": "par", "DIV": "par"}.get(op, op)
        a, b = val(kids[0]), val(kids[2])
        return {"dsl": f"{ARITH_NAMES.get(op, op)}({_lit(a)}, {_lit(b)})",
                "reformulation": f"{verb} {a} {link} {b}."}
    raise ValueError("AST arithmétique non reconnu")
