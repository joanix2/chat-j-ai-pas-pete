"""Fournisseurs `@input.*` : candidats extraits d'une question en langage naturel.

Source attendue : `sources["input"]`, un dictionnaire JSON produit par le pipeline NLP
(`Analysis.context`). Ce module ne dépend pas de spaCy ni du paquet `core.nlp` : il ne lit que ce
dictionnaire, ce qui garde le moteur grammatical indépendant du traitement du langage.

Chaque candidat conserve l'identifiant, le fragment, les positions et le type d'origine dans ses
métadonnées. Le type de grammaire demandé (`INTEGER`, `FLOAT`, `TEXT`...) détermine les candidats
compatibles ; une valeur convertie (montant -> nombre, quantité -> unité canonique) garde la trace de sa
forme d'origine.
"""
from __future__ import annotations

from typing import Any, Sequence

from .base import Candidate, ProviderContext, ProviderError, ref_name
from .registry import ProviderRegistry
from .relational import (AGGREGATES, FnProvider, _columns as _rel_columns, _neighbors as _rel_neighbors, _src_tables,
                         render_literal)

# type de grammaire demandé -> types de candidats d'entrée acceptés (ordre = préférence d'affichage)
COMPATIBLE: dict[str, tuple[str, ...]] = {
    "INTEGER": ("INTEGER",),
    "FLOAT": ("DECIMAL", "INTEGER", "MONEY", "QUANTITY"),
    "DECIMAL": ("DECIMAL", "INTEGER", "MONEY", "QUANTITY"),
    "NUMBER": ("INTEGER", "DECIMAL", "MONEY", "QUANTITY"),
    "TEXT": ("ENTITY", "TEXT"),
    "BOOLEAN": ("BOOLEAN",),
    "DATE": ("DATE",),
    "DATETIME": ("DATE", "TIME"),
    "TIME": ("TIME",),
    "MONEY": ("MONEY",),
    "PERCENT": ("PERCENT",),
    "QUANTITY": ("QUANTITY",),
    "DURATION": ("DURATION",),
    "DATE_RANGE": ("DATE_RANGE",),
    "ENTITY": ("ENTITY",),
}


def compatible_input_types(requested: str) -> tuple[str, ...]:
    return COMPATIBLE.get(requested.upper(), (requested.upper(),))


def python_value(c: dict[str, Any], requested: str | None = None) -> Any:
    """Valeur Python d'un candidat d'entrée, convertie vers le type de grammaire demandé."""
    v, t = c["normalized_value"], c["type"]
    if t == "MONEY":
        return v["amount"]
    if t == "PERCENT":
        return v["percent"] if (requested or "").upper() == "PERCENT" else v["ratio"]
    if t == "QUANTITY":
        return v["value"]
    if t == "DURATION":
        return v["value"]
    return v


def _inputs(ctx: ProviderContext) -> list[dict[str, Any]]:
    src = ctx.source("input")
    if not isinstance(src, dict) or "candidates" not in src:
        raise ProviderError("la source « input » doit être le contexte symbolique d'une analyse NLP")
    return sorted(src["candidates"], key=lambda c: (c["start"], c["end"], c["id"]))


def _meta(c: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {"input_id": c["id"], "input_type": c["type"], "start": c["start"], "end": c["end"],
            "raw_text": c["raw_text"], "extractor": c["extractor"], "source": c["source"], "status": c["status"],
            "preferred": c["preferred"], "group": c.get("group"), "confidence": c.get("confidence"), **extra}


def value_candidate(c: dict[str, Any], requested: str | None = None, kind: str = "value") -> Candidate:
    value = python_value(c, requested)
    nv = c["normalized_value"]
    extra: dict[str, Any] = {"value": value}
    if c["type"] == "QUANTITY":
        extra.update(unit=nv["unit"], dimension=nv["dimension"], original=nv.get("original"))
    elif c["type"] == "MONEY":
        extra.update(currency=nv["currency"])
    elif c["type"] == "ENTITY":
        extra.update(label=c["metadata"].get("label"), attribute=c["metadata"].get("attribute"))
    return Candidate(id=f"in:{c['id']}", name=c["raw_text"], kind=kind, type=requested or c["type"],
                     text=render_literal(value), description=f"{c['type']} « {c['raw_text']} » -> {value!r}",
                     metadata=_meta(c, **extra))


def _requested(args: Sequence[Any]) -> str:
    return ref_name(args[0]).upper()


def _values(ctx: ProviderContext, args: Sequence[Any]) -> list[Candidate]:
    requested = _requested(args)
    allowed = compatible_input_types(requested)
    out = []
    for c in _inputs(ctx):
        if c["type"] in allowed:
            if c["type"] == "ENTITY" and requested == "TEXT" and not isinstance(c["normalized_value"], str):
                continue
            out.append(value_candidate(c, requested))
    return out


def _entities(ctx: ProviderContext, args: Sequence[Any]) -> list[Candidate]:
    """Entités nommées ; l'argument filtre par étiquette, attribut (`Customers.city`) ou `ANY`."""
    wanted = ref_name(args[0])
    out = []
    for c in _inputs(ctx):
        md = c["metadata"]
        if c["type"] == "ENTITY" and (wanted.upper() == "ANY" or wanted in (md.get("label"), md.get("attribute"),
                                                                              md.get("table"))):
            out.append(value_candidate(c, "TEXT", kind="entity"))
    return out


def _by_types(*types: str, kind: str = "value"):
    def fn(ctx: ProviderContext, _: Sequence[Any]) -> list[Candidate]:
        return [value_candidate(c, None, kind) for c in _inputs(ctx) if c["type"] in types]
    return fn


def _date_ranges(ctx: ProviderContext, _: Sequence[Any]) -> list[Candidate]:
    out = []
    for c in _inputs(ctx):
        if c["type"] != "DATE_RANGE":
            continue
        v = c["normalized_value"]
        out.append(Candidate(
            id=f"in:{c['id']}", name=c["raw_text"], kind="range", type="DATE_RANGE", text="",
            description=f"période {v.get('start')} -> {v.get('end')}",
            metadata=_meta(c, value=v, range_start=v.get("start"), range_end=v.get("end_exclusive") or v.get("end"),
                           granularity=v.get("granularity"), open_end=v.get("open_end", False),
                           open_start=v.get("open_start", False))))
    return out


def _range_edge(which: str, closed_only: bool = False):
    def fn(ctx: ProviderContext, args: Sequence[Any]) -> list[Candidate]:
        r = args[0]
        if not isinstance(r, Candidate) or r.kind != "range":
            raise ProviderError("@input.range_start/@input.range_end attendent une période")
        if closed_only and (r.metadata.get("open_end") or r.metadata.get("open_start")):
            return []  # période ouverte : exprimée par un comparateur (@input.range_comparator), pas par BETWEEN
        v = r.metadata.get(f"range_{which}")
        if v is None:
            return []  # borne ouverte : aucun candidat, la dérivation doit choisir une autre production
        return [Candidate(id=f"{r.id}:{which}", name=str(v), kind="value", type="DATE", text=render_literal(v),
                          description=f"borne {which} de {r.name}",
                          metadata={**r.metadata, "value": v, "bound": which, "input_type": "DATE_RANGE"})]
    return fn


def _operators(family: str | None):
    def fn(ctx: ProviderContext, _: Sequence[Any]) -> list[Candidate]:
        out = []
        for c in _inputs(ctx):
            if c["type"] != "OPERATOR":
                continue
            v = c["normalized_value"]
            if family == "comparison" and v["family"] not in ("comparison", "text"):
                continue
            if family and family != "comparison" and v["family"] != family:
                continue
            kind = "comparator" if v["family"] in ("comparison", "text") else "operator"
            text = v["name"] if kind == "comparator" else v["symbol"]
            out.append(Candidate(id=f"in:{c['id']}", name=v["name"], kind=kind, type="BOOLEAN" if kind == "comparator" else None,
                                 text=text, description=f"{v['name']} ({c['raw_text']})",
                                 metadata=_meta(c, symbol=v["symbol"], family=v["family"], arity=v["arity"])))
        return out
    return fn


def _aggregations(ctx: ProviderContext, _: Sequence[Any]) -> list[Candidate]:
    return [Candidate(id=f"in:{c['id']}", name=c["normalized_value"]["name"], kind="aggregate", type=None,
                      description=f"{c['normalized_value']['name']} ({c['raw_text']})", metadata=_meta(c))
            for c in _inputs(ctx) if c["type"] == "AGGREGATION"]


def _tables(ctx: ProviderContext, _: Sequence[Any]) -> list[Candidate]:
    """Tables nommées dans la question, puis tables *impliquées* : cible d'un rôle d'association (« acheteur » ->
    clients) ou table d'une valeur connue de la base (« Paris » -> lieux). Une table impliquée n'est proposée que si
    elle n'est pas déjà nommée ; elle ne consomme pas le fragment (pas de groupe), qui reste disponible comme valeur."""
    out = [Candidate(id=f"in:{c['id']}", name=c["normalized_value"]["table"], kind="table", type="RELATION",
                     description=f"table {c['normalized_value']['table']} (« {c['raw_text']} »)", metadata=_meta(c))
           for c in _inputs(ctx) if c["type"] == "TABLE"]
    named = {c.name for c in out}
    for c in _inputs(ctx):
        if c["type"] == "RELATIONSHIP" and c.get("preferred", True):
            table, why = c["normalized_value"].get("target"), "rôle"
        elif c["type"] == "ENTITY" and (c.get("metadata") or {}).get("table"):
            table, why = c["metadata"]["table"], "valeur"
        else:
            continue
        if not table or table in named:
            continue
        named.add(table)
        out.append(Candidate(id=f"in:implied:{table}", name=table, kind="table", type="RELATION",
                             description=f"table {table} impliquée par le {why} « {c['raw_text']} »",
                             metadata={**_meta(c), "group": None, "implied": True, "implied_by": c["id"]}))
    return out


def _attributes(ctx: ProviderContext, _: Sequence[Any]) -> list[Candidate]:
    out = []
    for c in _inputs(ctx):
        if c["type"] != "ATTRIBUTE":
            continue
        v = c["normalized_value"]
        out.append(Candidate(
            id=f"in:{c['id']}", name=v["column"], kind="attribute", type=v["type"], text=v["qualified"],
            description=f"{v['qualified']} (« {c['raw_text']} »)",
            metadata=_meta(c, table=v["table"], column=v["column"], qualified=v["qualified"], nullable=True,
                           primary_key=False, foreign_key=False, semantic_type=v.get("semantic_type"),
                           unit=v.get("unit"))))
    return out


def _columns(ctx: ProviderContext, args: Sequence[Any]) -> list[Candidate]:
    """Attributs de la question appartenant aux tables d'une relation (source)."""
    tables = _src_tables(args[0])
    return [c for c in _attributes(ctx, ()) if c.metadata["table"] in tables]


def _neighbors(ctx: ProviderContext, args: Sequence[Any]) -> list[Candidate]:
    """Tables de la question (nommées ou impliquées) reliées à une table de la relation et pas encore présentes, puis
    les tables d'association (entités portant au moins deux clés étrangères, non nommées) qui mènent à une table de
    la question encore absente : « produits des commandes » passe par la table de lignes de commande."""
    reachable = {c.name for c in _rel_neighbors(ctx, args)}
    wanted = _tables(ctx, ())
    out = [c for c in wanted if c.name in reachable]
    present = set(_src_tables(args[0]))
    missing = {c.name for c in wanted} - present - reachable
    if missing:
        schema = ctx.source("schema")
        for t in sorted(reachable - {c.name for c in out}):
            fks = [r for r in schema.relationships if r.source == t]
            if len(fks) >= 2 and any(r.target in missing for r in fks):
                out.append(Candidate(id=f"in:bridge:{t}", name=t, kind="table", type="RELATION",
                                     description=f"table d'association {t} (vers {', '.join(sorted(missing))})",
                                     metadata={"bridge": True}))
    return out


def _implicit_equality(ctx: ProviderContext, args: Sequence[Any]) -> list[Candidate]:
    """Comparateur EQ implicite : « clients qui habitent à Bordeaux » ne contient aucun mot d'égalité.

    Il n'est proposé que si la question ne contient aucun comparateur explicite : la dérivation ne peut donc
    pas inventer d'égalité quand un autre comparateur a été écrit."""
    if any(c["type"] == "OPERATOR" and c["normalized_value"]["family"] in ("comparison", "text") for c in _inputs(ctx)):
        return []
    return [Candidate(id="in:implicit:EQ", name="EQ", kind="comparator", type="BOOLEAN", text="EQ",
                      description="égalité implicite (aucun comparateur dans la question)",
                      metadata={"implicit": True, "symbol": "=", "family": "comparison", "arity": 2,
                                "input_type": "OPERATOR"})]


def _comparable_columns(ctx: ProviderContext, args: Sequence[Any]) -> list[Candidate]:
    """Colonnes d'une relation pour lesquelles la question contient une valeur compatible (masquage exact)."""
    from ..constraints import compatible

    return [col for col in _rel_columns(ctx, args)
            if any(compatible(v, [col]) is None for v in _values(ctx, [col.type]))]


def _temporal_columns(ctx: ProviderContext, args: Sequence[Any]) -> list[Candidate]:
    """Colonnes DATE/DATETIME d'une relation (issues du schéma : une période (« depuis janvier ») ne nomme
    presque jamais la colonne ; les attributs mentionnés sont favorisés par le modèle heuristique)."""
    return [c for c in _rel_columns(ctx, args) if c.type in ("DATE", "DATETIME")]


def _aggregates(ctx: ProviderContext, args: Sequence[Any]) -> list[Candidate]:
    """Agrégations de la question applicables à une colonne du type donné."""
    requested = _requested(args)
    out = []
    for c in _aggregations(ctx, ()):
        allowed = AGGREGATES.get(c.name)
        if allowed is None or requested in allowed:
            out.append(c)
    return out


def _counts(ctx: ProviderContext, _: Sequence[Any]) -> list[Candidate]:
    return [c for c in _aggregations(ctx, ()) if c.name == "COUNT"]


def _range_comparator(ctx: ProviderContext, args: Sequence[Any]) -> list[Candidate]:
    """Comparateur d'une période ouverte : GTE (« depuis ») ou LT (« avant », borne exclue) ; aucun si fermée."""
    r = args[0]
    if not isinstance(r, Candidate) or r.kind != "range":
        raise ProviderError("@input.range_comparator attend une période")
    name = "GTE" if r.metadata.get("open_end") else "LT" if r.metadata.get("open_start") else None
    if name is None:
        return []
    return [Candidate(id=f"{r.id}:{name}", name=name, kind="comparator", type="BOOLEAN", text=name,
                      description=f"{name} déduit de la période ouverte « {r.name} »",
                      metadata={**r.metadata, "family": "comparison", "arity": 2})]


def _range_bound(ctx: ProviderContext, args: Sequence[Any]) -> list[Candidate]:
    r = args[0]
    if not isinstance(r, Candidate) or r.kind != "range":
        raise ProviderError("@input.range_bound attend une période")
    which = "start" if r.metadata.get("open_end") else "end" if r.metadata.get("open_start") else None
    return _range_edge(which)(ctx, args) if which else []


def _spans(ctx: ProviderContext, _: Sequence[Any]) -> list[Candidate]:
    """Fragments bruts (un par intervalle distinct) ; utile pour inspecter la couverture de la question."""
    seen: dict[tuple[int, int], dict[str, Any]] = {}
    for c in _inputs(ctx):
        seen.setdefault((c["start"], c["end"]), c)
    return [Candidate(id=f"in:span:{s}-{e}", name=c["raw_text"], kind="span", type="TEXT", text="",
                      metadata=_meta(c)) for (s, e), c in seen.items()]


def register_input(registry: ProviderRegistry) -> None:
    for path, params, desc, fn in (
        ("input.values", ("type",), "Valeurs de la question compatibles avec un type de grammaire", _values),
        ("input.entities", ("label",), "Entités nommées et valeurs connues (étiquette, attribut ou ANY)", _entities),
        ("input.numbers", (), "Nombres (entiers et décimaux)", _by_types("INTEGER", "DECIMAL")),
        ("input.integers", (), "Nombres entiers", _by_types("INTEGER")),
        ("input.dates", (), "Dates et heures", _by_types("DATE", "TIME")),
        ("input.date_ranges", (), "Périodes (intervalles de dates)", _date_ranges),
        ("input.range_start", ("range",), "Borne de début (incluse) d'une période", _range_edge("start", True)),
        ("input.range_end", ("range",), "Borne de fin (exclue) d'une période", _range_edge("end", True)),
        ("input.range_bound", ("range",), "Borne d'une période ouverte", _range_bound),
        ("input.range_comparator", ("range",), "Comparateur d'une période ouverte", _range_comparator),
        ("input.comparable_columns", ("source",), "Colonnes d'une relation comparables à une valeur de la question",
         _comparable_columns),
        ("input.temporal_columns", ("source",), "Colonnes de type date d'une relation", _temporal_columns),
        ("input.aggregates", ("type",), "Agrégations de la question applicables à un type", _aggregates),
        ("input.counts", (), "Agrégation COUNT de la question", _counts),
        ("input.quantities", (), "Quantités physiques normalisées", _by_types("QUANTITY")),
        ("input.money", (), "Montants avec devise", _by_types("MONEY")),
        ("input.operators", (), "Tous les opérateurs de la question", _operators(None)),
        ("input.comparators", (), "Opérateurs de comparaison", _operators("comparison")),
        ("input.arithmetic", (), "Opérateurs arithmétiques", _operators("arithmetic")),
        ("input.aggregations", (), "Agrégations de la question", _aggregations),
        ("input.tables", (), "Tables reconnues dans la question", _tables),
        ("input.attributes", (), "Attributs reconnus dans la question", _attributes),
        ("input.columns", ("source",), "Attributs de la question appartenant à une relation", _columns),
        ("input.neighbors", ("source",), "Tables de la question voisines d'une relation", _neighbors),
        ("input.implicit_equality", ("attribute",), "Comparateur EQ implicite (question sans comparateur)",
         _implicit_equality),
        ("input.spans", (), "Fragments de la question couverts par au moins un candidat", _spans),
    ):
        registry.register(FnProvider(path, params, desc, fn))
