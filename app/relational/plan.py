"""Algèbre relationnelle : plan typé construit depuis l'AST, signatures, schéma de sortie, contrôles sémantiques.

Le plan est l'intermédiaire entre l'AST normalisé (issu de la grammaire) et les compilateurs cibles.
Types : INTEGER FLOAT TEXT BOOLEAN DATE DATETIME NULL RELATION (+ COLUMN, DIRECTION, AGGREGATE pour la
vérification structurelle des signatures).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Union

from ..core.providers.relational import AGGREGATES, COMPARATORS
from ..schema.model import NUMERIC_TYPES, Schema

TYPES = ("INTEGER", "FLOAT", "TEXT", "BOOLEAN", "DATE", "DATETIME", "NULL", "RELATION")

# Signatures des opérateurs : (types des arguments, type du résultat). `COLUMN+` : une ou plusieurs colonnes.
SIGNATURES: dict[str, tuple[tuple[str, ...], str]] = {
    "SCAN": (("TABLE",), "RELATION"),
    "JOIN": (("RELATION", "TABLE", "BOOLEAN"), "RELATION"),
    "FILTER": (("RELATION", "BOOLEAN"), "RELATION"),
    "PROJECT": (("RELATION", "COLUMN+"), "RELATION"),
    "GROUP": (("RELATION", "COLUMN", "AGGREGATE"), "RELATION"),
    "SORT": (("RELATION", "COLUMN", "DIRECTION"), "RELATION"),
    "RANK": (("RELATION", "COLUMN", "AGGREGATE", "DIRECTION"), "RELATION"),  # groupes classés par leur agrégat
    "LIMIT": (("RELATION", "INTEGER"), "RELATION"),
    "DISTINCT": (("RELATION",), "RELATION"),
    "AND": (("BOOLEAN", "BOOLEAN"), "BOOLEAN"),
    "OR": (("BOOLEAN", "BOOLEAN"), "BOOLEAN"),
    "NOT": (("BOOLEAN",), "BOOLEAN"),
    "BETWEEN": (("COLUMN", "VALUE", "VALUE"), "BOOLEAN"),  # bornes incluses (SQL BETWEEN)
    "BETWEENDATES": (("COLUMN", "DATE", "DATE"), "BOOLEAN"),  # début inclus, fin exclue
    "IN": (("COLUMN", "VALUE+"), "BOOLEAN"),
    **{name: (("COLUMN", "VALUE") if arity == 2 else ("COLUMN",), "BOOLEAN")
       for name, (arity, _, _) in COMPARATORS.items()},
    **{name: (("COLUMN",), "AGGREGATE") for name in AGGREGATES},
}


class AstError(ValueError):
    """AST non conforme au DSL relationnel (niveau structurel)."""

    def __init__(self, message: str, node_id: int | None = None):
        super().__init__(message)
        self.node_id = node_id


@dataclass(frozen=True)
class Col:
    table: str
    column: str
    type: str

    @property
    def qualified(self) -> str:
        return f"{self.table}.{self.column}"


@dataclass(frozen=True)
class Val:
    value: Any
    type: str


@dataclass(frozen=True)
class Scan:
    table: str


@dataclass(frozen=True)
class Join:
    left: "Rel"
    table: str
    on: tuple[str, str, str, str]  # (table gauche, colonne gauche, table droite, colonne droite)


@dataclass(frozen=True)
class Compare:
    op: str
    col: Col
    value: Val | None = None  # None pour IS_NULL / IS_NOT_NULL


@dataclass(frozen=True)
class Between:
    col: Col
    low: Val
    high: Val


@dataclass(frozen=True)
class BetweenDates:
    """Intervalle temporel semi-ouvert : `start <= col < end` (début inclus, fin exclue)."""

    col: Col
    start: Val
    end: Val


@dataclass(frozen=True)
class InList:
    col: Col
    values: tuple[Val, ...]


@dataclass(frozen=True)
class And:
    left: "Pred"
    right: "Pred"


@dataclass(frozen=True)
class Or:
    left: "Pred"
    right: "Pred"


@dataclass(frozen=True)
class Not:
    operand: "Pred"


Pred = Union[Compare, Between, BetweenDates, InList, And, Or, Not]


@dataclass(frozen=True)
class Agg:
    fn: str  # COUNT SUM AVG MIN MAX
    col: Col | None  # None : COUNT(*)

    @property
    def alias(self) -> str:
        return "count_all" if self.col is None else f"{self.fn.lower()}_{self.col.column}"


@dataclass(frozen=True)
class Filter:
    source: "Rel"
    pred: Pred


@dataclass(frozen=True)
class Project:
    source: "Rel"
    cols: tuple[Col, ...]


@dataclass(frozen=True)
class Group:
    source: "Rel"
    key: Col | None  # None : agrégat global (une seule ligne)
    agg: Agg
    show_agg: bool = True  # False : l'agrégat ne sert qu'au classement (RankGroups), seule la clé est affichée


@dataclass(frozen=True)
class Sort:
    source: "Rel"
    col: Col | None  # None : tri par l'agrégat du Group immédiatement en dessous (RankGroups)
    direction: str


@dataclass(frozen=True)
class Limit:
    source: "Rel"
    n: int


@dataclass(frozen=True)
class Distinct:
    source: "Rel"


Rel = Union[Scan, Join, Filter, Project, Group, Sort, Limit, Distinct]


@dataclass(frozen=True)
class OutCol:
    name: str
    type: str
    table: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "type": self.type, "table": self.table}


# -- AST -> plan ---------------------------------------------------------------

def _cand(node: dict[str, Any]) -> dict[str, Any]:
    c = node.get("candidate")
    if not c:
        raise AstError(f"nœud « {node.get('type')} » sans candidat", node.get("id"))
    return c


def _col(node: dict[str, Any]) -> Col:
    c = _cand(node)
    if c["kind"] != "attribute":
        raise AstError(f"colonne attendue, reçu « {node.get('value')} »", node.get("id"))
    return Col(c["metadata"]["table"], c["metadata"]["column"], c["type"])


def _val(node: dict[str, Any]) -> Val:
    c = _cand(node)
    if c["kind"] != "value":
        raise AstError(f"valeur attendue, reçu « {node.get('value')} »", node.get("id"))
    return Val(c["metadata"].get("value"), c["type"])


def _kids(node: dict[str, Any], n: int | None = None, *, name: str = "") -> list[dict[str, Any]]:
    kids = node.get("children") or []
    if n is not None and len(kids) != n:
        raise AstError(f"{name or node['type']} attend {n} enfant(s), reçu {len(kids)}", node.get("id"))
    return kids


def _leaf_cols(node: dict[str, Any]) -> list[Col]:
    if node.get("candidate"):
        return [_col(node)]
    return [_col(k) for k in _kids(node)]


def ast_to_plan(node: dict[str, Any]) -> Rel:
    """Construit le plan relationnel ; lève `AstError` si l'AST n'a pas la forme attendue."""
    t = node["type"]
    if t == "Scan":
        return Scan(_cand(node)["name"])
    if t == "Join":
        left, scan, on = _kids(node, 3)
        c = _cand(on)
        if c["kind"] != "join_condition":
            raise AstError("condition de jointure attendue", on.get("id"))
        m = c["metadata"]
        if _cand(scan)["kind"] != "table":
            raise AstError("table attendue comme second argument de JOIN", scan.get("id"))
        return Join(ast_to_plan(left), _cand(scan)["name"],
                    (m["left_table"], m["left_column"], m["right_table"], m["right_column"]))
    if t == "Filter":
        src, pred = _kids(node, 2)
        return Filter(ast_to_plan(src), _pred(pred))
    if t == "Project":
        kids = _kids(node)
        if len(kids) < 2:
            raise AstError("PROJECT attend une relation et au moins une colonne", node.get("id"))
        return Project(ast_to_plan(kids[0]), tuple(c for k in kids[1:] for c in _leaf_cols(k)))
    if t == "Distinct":
        return Distinct(ast_to_plan(_kids(node, 1)[0]))
    if t == "Sort":
        src, col, direction = _kids(node, 3)
        d = _cand(direction)
        if d["kind"] != "direction":
            raise AstError("sens de tri attendu", direction.get("id"))
        return Sort(ast_to_plan(src), _col(col), d["name"])
    if t == "Limit":
        src, n = _kids(node, 2)
        val = _val(n)
        if val.type != "INTEGER" or not isinstance(val.value, int) or val.value < 0:
            raise AstError("LIMIT attend un entier positif", n.get("id"))
        return Limit(ast_to_plan(src), val.value)
    if t == "RankGroups":
        # « la ville qui a le plus de vols » : GROUP BY ville ORDER BY COUNT(*) DESC ; seule la clé est affichée
        src, key, agg, direction = _kids(node, 4)
        d = _cand(direction)
        if d["kind"] != "direction":
            raise AstError("sens de tri attendu", direction.get("id"))
        return Sort(Group(ast_to_plan(src), _col(key), _agg(agg), show_agg=False), None, d["name"])
    if t == "Group":
        src, key, agg = _kids(node, 3)
        return Group(ast_to_plan(src), _col(key), _agg(agg))
    if t == "Summary":
        src, agg = _kids(node, 2)
        return Group(ast_to_plan(src), None, _agg(agg))
    raise AstError(f"opérateur relationnel inconnu « {t} »", node.get("id"))


def _agg(node: dict[str, Any]) -> Agg:
    if node["type"] == "CountAll":
        return Agg("COUNT", None)
    if node["type"] == "Aggregate":
        fn, col = _kids(node, 2)
        c = _cand(fn)
        if c["kind"] != "aggregate":
            raise AstError("fonction d'agrégation attendue", fn.get("id"))
        return Agg(c["name"], _col(col))
    raise AstError(f"agrégat inconnu « {node['type']} »", node.get("id"))


def _pred(node: dict[str, Any]) -> Pred:
    t = node["type"]
    if t == "Compare":
        op, col, val = _kids(node, 3)
        return Compare(_op(op, 2), _col(col), _val(val))
    if t == "NullTest":
        op, col = _kids(node, 2)
        return Compare(_op(op, 1), _col(col))
    if t == "Between":
        col, lo, hi = _kids(node, 3)
        return Between(_col(col), _val(lo), _val(hi))
    if t == "BetweenDates":
        col, lo, hi = _kids(node, 3)
        return BetweenDates(_col(col), _val(lo), _val(hi))
    if t == "InList":
        kids = _kids(node)
        if len(kids) < 2:
            raise AstError("IN attend une colonne et au moins une valeur", node.get("id"))
        return InList(_col(kids[0]), tuple(_val(k) for k in kids[1:]))
    if t in ("And", "Or"):
        a, b = _kids(node, 2)
        return (And if t == "And" else Or)(_pred(a), _pred(b))
    if t == "Not":
        return Not(_pred(_kids(node, 1)[0]))
    raise AstError(f"prédicat inconnu « {t} »", node.get("id"))


def _op(node: dict[str, Any], arity: int) -> str:
    c = _cand(node)
    if c["kind"] != "comparator" or c["name"] not in COMPARATORS:
        raise AstError(f"comparateur attendu, reçu « {node.get('value')} »", node.get("id"))
    if COMPARATORS[c["name"]][0] != arity:
        raise AstError(f"{c['name']} d'arité {COMPARATORS[c['name']][0]}, {arity} attendue", node.get("id"))
    return c["name"]


# -- schéma de sortie -----------------------------------------------------------

def tables_of(rel: Rel) -> list[str]:
    if isinstance(rel, Scan):
        return [rel.table]
    if isinstance(rel, Join):
        return tables_of(rel.left) + [rel.table]
    if isinstance(rel, Group):
        return tables_of(rel.source)
    return tables_of(rel.source)


def output_schema(rel: Rel, schema: Schema) -> list[OutCol]:
    """Colonnes produites par une relation (nom, type, table d'origine)."""
    if isinstance(rel, (Scan, Join)):
        cols: list[OutCol] = []
        for t in tables_of(rel):
            ent = schema.entity(t)
            if ent is None:
                raise AstError(f"table inconnue « {t} »")
            cols += [OutCol(a.name, a.type, t) for a in ent.attributes]
        return cols
    if isinstance(rel, (Filter, Sort, Limit, Distinct)):
        return output_schema(rel.source, schema)
    if isinstance(rel, Project):
        names = [c.column for c in rel.cols]
        return [OutCol(c.qualified if names.count(c.column) > 1 else c.column, c.type, c.table) for c in rel.cols]
    if isinstance(rel, Group):
        agg_type = "INTEGER" if rel.agg.fn == "COUNT" else "FLOAT" if rel.agg.fn == "AVG" else rel.agg.col.type  # type: ignore[union-attr]
        agg_col = OutCol(rel.agg.alias, agg_type)
        if rel.key is None:
            return [agg_col]
        key = OutCol(rel.key.column, rel.key.type, rel.key.table)
        return [key, agg_col] if rel.show_agg else [key]
    raise AstError("relation inconnue")


# -- contrôles sémantiques ---------------------------------------------------------

@dataclass
class Issue:
    level: str  # "structure" | "semantic"
    code: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"level": self.level, "code": self.code, "message": self.message}


def check_semantics(rel: Rel, schema: Schema) -> list[Issue]:
    issues: list[Issue] = []
    scope = set(tables_of(rel))

    def issue(code: str, msg: str) -> None:
        issues.append(Issue("semantic", code, msg))

    def check_col(c: Col, scope_tables: set[str]) -> None:
        ent = schema.entity(c.table)
        attr = ent.attribute(c.column) if ent else None
        if ent is None or attr is None:
            issue("UNKNOWN_COLUMN", f"colonne inconnue {c.qualified}")
            return
        # une colonne texte ne contenant que des nombres (profil de la base) se compare comme un nombre
        if attr.type != c.type and not (attr.type == "TEXT" and c.type in ("INTEGER", "FLOAT")):
            issue("TYPE_MISMATCH", f"{c.qualified} : type {c.type} déclaré, {attr.type} dans le schéma")
        if c.table not in scope_tables:
            issue("OUT_OF_SCOPE", f"{c.qualified} : table absente de la relation")

    def check_val(c: Col, v: Val) -> None:
        if v.type != c.type and not (v.type == "DATE" and c.type == "DATETIME"):
            issue("VALUE_TYPE", f"valeur {v.value!r} de type {v.type} incompatible avec {c.qualified} ({c.type})")

    def walk_pred(p: Pred, sc: set[str]) -> None:
        if isinstance(p, Compare):
            check_col(p.col, sc)
            allowed = COMPARATORS[p.op][2]
            if allowed is not None and p.col.type not in allowed:
                issue("OPERATOR_TYPE", f"{p.op} inapplicable au type {p.col.type} ({p.col.qualified})")
            if p.value is not None:
                check_val(p.col, p.value)
        elif isinstance(p, Between):
            check_col(p.col, sc)
            check_val(p.col, p.low)
            check_val(p.col, p.high)
            if p.low.value is not None and p.high.value is not None and p.low.value > p.high.value:
                issue("BETWEEN_ORDER", f"bornes BETWEEN inversées : {p.low.value!r} > {p.high.value!r}")
        elif isinstance(p, BetweenDates):
            check_col(p.col, sc)
            if p.col.type not in ("DATE", "DATETIME"):
                issue("OPERATOR_TYPE", f"BetweenDates inapplicable au type {p.col.type} ({p.col.qualified})")
            if p.start.value is not None and p.end.value is not None and str(p.start.value) >= str(p.end.value):
                issue("BETWEEN_ORDER", f"intervalle vide : {p.start.value!r} >= {p.end.value!r} (fin exclue)")
        elif isinstance(p, InList):
            check_col(p.col, sc)
            for v in p.values:
                check_val(p.col, v)
        elif isinstance(p, (And, Or)):
            walk_pred(p.left, sc)
            walk_pred(p.right, sc)
        elif isinstance(p, Not):
            walk_pred(p.operand, sc)

    def walk(r: Rel) -> None:
        if isinstance(r, Scan):
            if schema.entity(r.table) is None:
                issue("UNKNOWN_TABLE", f"table inconnue « {r.table} »")
        elif isinstance(r, Join):
            walk(r.left)
            left_tables = set(tables_of(r.left))
            lt, lc, rt, rc = r.on
            if rt != r.table or lt not in left_tables:
                issue("JOIN_SCOPE", f"condition de jointure incohérente avec les tables ({lt} -> {rt})")
            if not any((x.source, x.source_attribute, x.target, x.target_attribute) in ((lt, lc, rt, rc), (rt, rc, lt, lc))
                       for x in schema.relationships):
                issue("JOIN_NOT_FK", f"{lt}.{lc} = {rt}.{rc} ne correspond à aucune relation du schéma")
            if schema.entity(r.table) is None:
                issue("UNKNOWN_TABLE", f"table inconnue « {r.table} »")
        elif isinstance(r, Filter):
            walk(r.source)
            walk_pred(r.pred, set(tables_of(r.source)))
        elif isinstance(r, Project):
            walk(r.source)
            sc = set(tables_of(r.source))
            for c in r.cols:
                check_col(c, sc)
            if len(set(r.cols)) != len(r.cols):
                issue("DUPLICATE_COLUMN", "colonne répétée dans PROJECT")
        elif isinstance(r, Group):
            walk(r.source)
            sc = set(tables_of(r.source))
            if r.key is not None:
                check_col(r.key, sc)
            if r.agg.col is not None:
                check_col(r.agg.col, sc)
                allowed = AGGREGATES[r.agg.fn]
                if allowed is not None and r.agg.col.type not in allowed:
                    issue("AGGREGATE_TYPE", f"{r.agg.fn} inapplicable au type {r.agg.col.type}")
        elif isinstance(r, Sort):
            walk(r.source)
            if r.col is None:
                if not isinstance(r.source, Group) or r.source.key is None:
                    issue("SORT_AGGREGATE", "tri par agrégat sans regroupement en dessous")
            else:
                check_col(r.col, set(tables_of(r.source)))
        elif isinstance(r, (Limit, Distinct)):
            walk(r.source)

    walk(rel)
    del scope
    return issues


def check_structure(rel: Rel) -> list[Issue]:
    """Types des arguments selon `SIGNATURES` (RELATION/BOOLEAN) ; la forme est déjà imposée par `ast_to_plan`."""
    issues: list[Issue] = []

    def kind(x: Any) -> str:
        if isinstance(x, (Scan, Join, Filter, Project, Group, Sort, Limit, Distinct)):
            return "RELATION"
        return "BOOLEAN"

    def expect(op: str, got: Any, i: int) -> None:
        want = SIGNATURES[op][0][i]
        if want in ("RELATION", "BOOLEAN") and kind(got) != want:
            issues.append(Issue("structure", "SIGNATURE", f"{op} : argument {i + 1} de type {kind(got)}, {want} attendu"))

    def walk(x: Any) -> None:
        if isinstance(x, Join):
            expect("JOIN", x.left, 0); walk(x.left)
        elif isinstance(x, Filter):
            expect("FILTER", x.source, 0); expect("FILTER", x.pred, 1); walk(x.source); walk(x.pred)
        elif isinstance(x, (Project, Group, Sort, Limit, Distinct)):
            expect(type(x).__name__.upper(), x.source, 0); walk(x.source)
        elif isinstance(x, (And, Or)):
            expect(type(x).__name__.upper(), x.left, 0); expect(type(x).__name__.upper(), x.right, 1)
            walk(x.left); walk(x.right)
        elif isinstance(x, Not):
            expect("NOT", x.operand, 0); walk(x.operand)

    walk(rel)
    return issues
