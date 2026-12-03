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

import re
from dataclasses import replace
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


# négation qui précède un fragment (« ne sont pas en stock », « non livrées », « hors stock ») : fenêtre courte,
# pour ne pas rattacher la négation d'une autre proposition
_NEGATION_BEFORE = re.compile(r"(?:\b(?:pas|non|hors|plus|jamais|aucun(?:e|s|es)?|not|no|non-)\s+(?:\w+\s+){0,2})$", re.I)
# négations dans toute la question (« sans doublons » est une demande de Distinct, pas une négation)
NEGATION = re.compile(r"\b(?:ne|n'|n’)\b|\bpas\b|\bjamais\b|\baucun(?:e|s|es)?\b|\bnon\b|\bsauf\b|\bexcepté\b|"
                      r"\bhormis\b|\bsans\b(?!\s+(?:doublons?|répétition))|\bnot\b|\bexcept\b|\bwithout\b", re.I)


def negated_before(text: str, start: int) -> bool:
    return bool(_NEGATION_BEFORE.search(text[max(0, start - 40):start]))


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


def _boolean_mentions(ctx: ProviderContext) -> list[Candidate]:
    """Attribut booléen nommé (« produits en stock ») : condition implicite `attribut = vrai`, ou `faux` sous une
    négation (« qui ne sont pas en stock »). La valeur garde l'identifiant du fragment de l'attribut."""
    src = ctx.source("input")
    text = src.get("question") or ""
    out = []
    for c in _inputs(ctx):
        v = c["normalized_value"]
        if c["type"] != "ATTRIBUTE" or not isinstance(v, dict) or v.get("type") != "BOOLEAN":
            continue
        neg = negated_before(text, c["start"])
        out.append(Candidate(id=f"in:{c['id']}:bool", name=c["raw_text"], kind="value", type="BOOLEAN",
                             text=render_literal(not neg),
                             description=f"« {c['raw_text']} » {'nié' if neg else 'affirmé'} -> {v['qualified']} = "
                                         f"{'faux' if neg else 'vrai'}",
                             metadata=_meta(c, value=not neg, attribute=v["qualified"], negated=neg,
                                            implicit_boolean=True)))
    return out


def _values(ctx: ProviderContext, args: Sequence[Any]) -> list[Candidate]:
    requested = _requested(args)
    allowed = compatible_input_types(requested)
    out = _boolean_mentions(ctx) if requested == "BOOLEAN" else []
    text = ctx.source("input").get("question") or ""
    for c in _inputs(ctx):
        if c["type"] in allowed:
            if c["type"] == "ENTITY" and requested == "TEXT" and not isinstance(c["normalized_value"], str):
                continue
            v = value_candidate(c, requested)
            if c["type"] in ("ENTITY", "TEXT") and negated_before(text, c["start"]):
                v.metadata["negated"] = True  # « qui n'habitent pas à Paris » : égalité implicite niée (NEQ)
            out.append(v)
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
            if family == "comparison" and (v["family"] not in ("comparison", "text") or v.get("arity", 2) != 2):
                continue  # BETWEEN (ternaire) a sa propre production : @input.between
            if family and family != "comparison" and v["family"] != family:
                continue
            kind = "comparator" if v["family"] in ("comparison", "text") else "operator"
            text = v["name"] if kind == "comparator" else v["symbol"]
            out.append(Candidate(id=f"in:{c['id']}", name=v["name"], kind=kind, type="BOOLEAN" if kind == "comparator" else None,
                                 text=text, description=f"{v['name']} ({c['raw_text']})",
                                 metadata=_meta(c, symbol=v["symbol"], family=v["family"], arity=v["arity"])))
        return out
    return fn


def _between(ctx: ProviderContext, _: Sequence[Any]) -> list[Candidate]:
    """« entre 30 et 40 » : opérateur ternaire. Texte vide : il ne produit pas de nœud, la production `Between`
    porte le sens (colonne, borne basse, borne haute ; bornes incluses comme en SQL)."""
    return [Candidate(id=f"in:{c['id']}", name="BETWEEN", kind="comparator", type="BOOLEAN", text="",
                      description=f"BETWEEN ({c['raw_text']}), bornes incluses",
                      metadata=_meta(c, symbol="BETWEEN", family="comparison", arity=3))
            for c in _inputs(ctx) if c["type"] == "OPERATOR" and c["normalized_value"]["name"] == "BETWEEN"]


def _aggregations(ctx: ProviderContext, _: Sequence[Any]) -> list[Candidate]:
    return [Candidate(id=f"in:{c['id']}", name=c["normalized_value"]["name"], kind="aggregate", type=None,
                      description=f"{c['normalized_value']['name']} ({c['raw_text']})", metadata=_meta(c))
            for c in _inputs(ctx) if c["type"] == "AGGREGATION"]


def _tables(ctx: ProviderContext, _: Sequence[Any]) -> list[Candidate]:
    """Tables nommées dans la question, puis tables *impliquées* : cible d'un rôle d'association (« acheteur » ->
    clients), table d'une valeur connue de la base (« Paris » -> lieux) ou d'un attribut nommé (« quantité » -> lignes). Une table impliquée n'est proposée que si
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
        elif c["type"] == "ATTRIBUTE" and c.get("preferred", True):
            # « la quantité totale commandée » : la quantité est une colonne des lignes de commande
            table, why = c["normalized_value"].get("table"), "attribut"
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

    Si la question contient aussi un comparateur explicite, l'égalité implicite est « restreinte » : la contrainte
    `compatible(a, op)` ne l'accepte que pour une valeur textuelle ou booléenne (« clients de Lyon de plus de 30
    ans ») ; la dérivation ne peut donc pas remplacer « plus de 30 » par une égalité."""
    restricted = any(c["type"] == "OPERATOR" and c["normalized_value"]["family"] in ("comparison", "text")
                     for c in _inputs(ctx))
    note = " (valeurs textuelles seulement : la question contient un comparateur explicite)" if restricted else ""
    out = [Candidate(id="in:implicit:EQ", name="EQ", kind="comparator", type="BOOLEAN", text="EQ",
                     description="égalité implicite" + note,
                     metadata={"implicit": True, "restricted": restricted, "symbol": "=", "family": "comparison",
                               "arity": 2, "input_type": "OPERATOR", "negation": False})]
    text = ctx.source("input").get("question") or ""
    if any(c["type"] in ("ENTITY", "TEXT") and negated_before(text, c["start"]) for c in _inputs(ctx)):
        out.append(Candidate(id="in:implicit:NEQ", name="NEQ", kind="comparator", type="BOOLEAN", text="NEQ",
                             description="différence implicite (valeur niée : « pas à Paris »)" + note,
                             metadata={"implicit": True, "restricted": restricted, "symbol": "<>",
                                       "family": "comparison", "arity": 2, "input_type": "OPERATOR",
                                       "negation": True}))
    return out


def _comparable_columns(ctx: ProviderContext, args: Sequence[Any]) -> list[Candidate]:
    """Colonnes d'une relation pour lesquelles la question contient une valeur compatible (masquage exact)."""
    from ..constraints import compatible

    profiles = ctx.source("input").get("column_profiles") or {}
    out = []
    for col in _rel_columns(ctx, args):
        prof = profiles.get(col.metadata["qualified"])
        if prof is not None:
            # plage lue dans la base ; une colonne texte qui ne contient que des nombres (années) se compare à un nombre
            col = replace(col, type="INTEGER" if prof["numeric_text"] else col.type,
                          metadata={**col.metadata, "profile": prof})
        if any(compatible(v, [col]) is None for v in _values(ctx, [col.type])):
            out.append(col)
    return out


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


def _orderings(limited: bool | None, counted: bool | None = False):
    """Demandes de tri de la question (candidat `direction` : ASC / DESC). `limited` : seulement celles qui imposent
    une limite (superlatif, « top 3 »), seulement celles qui n'en imposent pas, ou toutes (None). `counted` :
    classement de groupes par leur nombre de lignes (« the most flights »), ou tri de lignes par une colonne."""
    def fn(ctx: ProviderContext, _: Sequence[Any]) -> list[Candidate]:
        out = []
        for c in _inputs(ctx):
            if c["type"] != "ORDER":
                continue
            v = c["normalized_value"]
            if limited is not None and bool(v.get("limit")) != limited:
                continue
            if counted is not None and bool(v.get("counted")) != counted:
                continue
            out.append(Candidate(id=f"in:{c['id']}", name=v["direction"], kind="direction", type="DIRECTION",
                                 text=v["direction"], description=f"tri {v['direction']} (« {c['raw_text']} »)",
                                 metadata=_meta(c, limit=v.get("limit"), hint=v.get("hint"))))
        return out
    return fn


def _order_limits(ctx: ProviderContext, _: Sequence[Any]) -> list[Candidate]:
    """LIMIT impliqué par une demande de tri (« the youngest » -> 1, « top 3 » -> 3). Identifiant propre : la valeur
    ne consomme pas le fragment de la direction (contrainte unused)."""
    out = []
    for c in _inputs(ctx):
        n = (c["normalized_value"] or {}).get("limit") if c["type"] == "ORDER" else None
        if n:
            out.append(Candidate(id=f"in:{c['id']}:limit", name=str(n), kind="value", type="INTEGER", text=str(n),
                                 description=f"LIMIT {n} (« {c['raw_text']} »)",
                                 # rôle distinct du même fragment : pas de groupe (sinon `unused` le bloquerait
                                 # dès que la direction est utilisée)
                                 metadata={**_meta(c, value=int(n)), "input_id": c["id"], "group": None}))
    return out


def _sort_columns(ctx: ProviderContext, args: Sequence[Any]) -> list[Candidate]:
    """Colonnes d'une relation sur lesquelles trier. Masquage par les indices de la question, du plus précis au plus
    large : colonne désignée par le superlatif (« youngest » -> age), puis colonnes nommées dans la question, puis
    toutes les colonnes non techniques de la relation."""
    cols = _rel_columns(ctx, args)
    # « ordered by age », « in descending order of age » : la colonne nommée juste après la tournure de tri
    bound = set()
    # « with the highest capacity » : la colonne qui suit immédiatement le superlatif
    for o in _inputs(ctx):
        if o["type"] != "ORDER":
            continue
        window = 20 if (o["normalized_value"] or {}).get("explicit") else 2
        after = [a for a in _inputs(ctx) if a["type"] == "ATTRIBUTE" and 0 <= a["start"] - o["end"] <= window]
        if (o["normalized_value"] or {}).get("explicit"):
            after += [a for a in _inputs(ctx) if a["type"] == "ATTRIBUTE" and 0 <= o["start"] - a["end"] <= 3]
        bound |= {a["normalized_value"]["qualified"] for a in after}
    if bound:
        hit = [c for c in cols if c.metadata.get("qualified") in bound]
        if hit:
            return hit
    hints = {((c["normalized_value"] or {}).get("hint") or "").lower() for c in _inputs(ctx) if c["type"] == "ORDER"}
    hints.discard("")
    hinted = [c for c in cols if any(h in c.name.lower() for h in hints)]
    if hinted:
        return hinted
    named = {c.metadata.get("qualified") for c in _columns(ctx, args)}
    mentioned = [c for c in cols if c.metadata.get("qualified") in named]
    if mentioned:
        return mentioned
    return [c for c in cols if not c.metadata.get("primary_key") and not c.metadata.get("foreign_key")] or cols


def _group_keys(ctx: ProviderContext, args: Sequence[Any]) -> list[Candidate]:
    """Clés de regroupement pour classer des groupes (« la ville qui a le plus de vols »), guidées par les
    cardinalités du diagramme UML : dans une jointure, la clé appartient au côté « un » d'une association un-à-plusieurs
    de la relation (on compte les lignes du côté « plusieurs ») ; sans jointure, à la table elle-même. Parmi ces
    tables : les colonnes nommées dans la question, sinon la colonne d'affichage (premier attribut texte non clé) des
    entités nommées."""
    schema = ctx.source("schema")
    tables = list(_src_tables(args[0]))
    if len(tables) > 1:
        allowed = {r.target for r in schema.relationships
                   if r.source in tables and r.target in tables and r.kind != "one_to_one"}
    else:
        allowed = set(tables)
    cols = [c for c in _rel_columns(ctx, args) if c.metadata.get("table") in allowed]
    named = {c.metadata.get("qualified") for c in _columns(ctx, args)}
    hit = [c for c in cols if c.metadata.get("qualified") in named]
    if hit:
        return hit
    entities = {c["normalized_value"].get("table") for c in _inputs(ctx) if c["type"] == "TABLE"} & allowed
    out = []
    for t in sorted(entities):
        text = [c for c in cols if c.metadata.get("table") == t and c.type == "TEXT"
                and not c.metadata.get("primary_key") and not c.metadata.get("foreign_key")]
        text.sort(key=lambda c: "name" not in c.name.lower())
        out += text[:1]
    return out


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
        ("input.orderings", (), "Demandes de tri (sens)", _orderings(None)),
        ("input.limited_orderings", (), "Demandes de tri avec limite (superlatif, top N)", _orderings(True)),
        ("input.unlimited_orderings", (), "Demandes de tri sans limite (« ordered by »)", _orderings(False)),
        ("input.order_limits", (), "Limites impliquées par un tri", _order_limits),
        ("input.counted_orderings", (), "Classements de groupes par nombre de lignes (« the most flights »)",
         _orderings(True, True)),
        ("input.group_keys", ("source",), "Clés de regroupement d'un classement, guidées par les cardinalités UML",
         _group_keys),
        ("input.sort_columns", ("source",), "Colonnes d'une relation sur lesquelles trier", _sort_columns),
        ("input.quantities", (), "Quantités physiques normalisées", _by_types("QUANTITY")),
        ("input.money", (), "Montants avec devise", _by_types("MONEY")),
        ("input.operators", (), "Tous les opérateurs de la question", _operators(None)),
        ("input.comparators", (), "Opérateurs de comparaison binaires", _operators("comparison")),
        ("input.between", (), "Opérateur « entre … et … » (bornes incluses)", _between),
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
