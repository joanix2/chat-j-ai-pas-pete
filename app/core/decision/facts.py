"""Faits tirés de la question analysée : ce que la question mentionne, sans aucune préférence ni poids.

Ces faits (tables, attributs, opérateurs et agrégats nommés, valeurs extraites, « ou », « par », « sans doublons »,
jointures nécessaires sur le graphe UML...) sont des **entrées** des modèles de décision appris (`features.py`,
`reader.py`). Le choix entre actions est appris ; aucune règle de pondération n'est écrite à la main.
"""
from __future__ import annotations

import re
from typing import Any, Mapping

from ..transition import State

# Compatibilité attribut (type de colonne) -> types d'entrée plausibles
ATTRIBUTE_INPUT_TYPES: dict[str, tuple[str, ...]] = {
    "INTEGER": ("INTEGER",), "FLOAT": ("DECIMAL", "INTEGER", "MONEY", "QUANTITY"), "TEXT": ("ENTITY", "TEXT"),
    "BOOLEAN": ("BOOLEAN",), "DATE": ("DATE", "DATE_RANGE"), "DATETIME": ("DATE", "DATE_RANGE", "TIME"),
}
PROVIDER_INPUT_TYPES: dict[str, tuple[str, ...]] = {
    "input.dates": ("DATE", "TIME"), "input.date_ranges": ("DATE_RANGE",), "input.quantities": ("QUANTITY",),
    "input.money": ("MONEY",), "input.numbers": ("INTEGER", "DECIMAL"), "input.integers": ("INTEGER",),
    "input.tables": ("TABLE",), "input.attributes": ("ATTRIBUTE",), "input.aggregations": ("AGGREGATION",),
    "input.counts": ("AGGREGATION",),
    "input.comparators": ("OPERATOR",), "input.arithmetic": ("OPERATOR",), "input.operators": ("OPERATOR",),
    "input.entities": ("ENTITY",),
}


FILTER_VALUE_TYPES = ("INTEGER", "DECIMAL", "MONEY", "PERCENT", "QUANTITY", "DURATION", "DATE", "DATE_RANGE", "TIME",
                      "BOOLEAN", "ENTITY", "TEXT")
_GROUPING = re.compile(r"\b(par|chaque|each|every|per|by)\b", re.I)
_DISJUNCTION = re.compile(r"\b(ou|or)\b", re.I)
# étiquette d'entité nommée -> types sémantiques d'attribut (« Martin » (PER) -> nom de personne)
ENTITY_SEMANTICS = {"PER": ("PERSON", "NAME"), "LOC": ("CITY", "COUNTRY", "LOCATION", "ADDRESS"),
                    "ORG": ("ORGANIZATION", "COMPANY")}
_DISTINCT = re.compile(r"\b(doublons?|distincts?|distinctes?|différents|différentes|uniques?|distinct)\b", re.I)


def question_facts(context: Mapping[str, Any] | None, state: State | None = None) -> dict[str, Any]:
    """Faits de la question. `state` (facultatif) donne accès au schéma pour compter les jointures nécessaires."""
    ctx = context if context is not None else state.context.sources.get("input") or {}
    cands = ctx.get("candidates", [])
    preferred = {c["id"] for c in cands if c.get("preferred")}
    values = []
    for v in ctx.get("values", []):
        values.append(v["value"]["amount"] if v["type"] == "MONEY" and isinstance(v["value"], dict) else
                      v["value"]["value"] if isinstance(v["value"], dict) and "value" in v["value"] else v["value"])
    return {"tables": set(ctx.get("tables", [])), "attributes": set(ctx.get("attributes", [])),
            "ops": set(ctx.get("operators", [])), "aggs": set(ctx.get("aggregations", [])),
            "values": values, "preferred": preferred, "relationships": set(ctx.get("relationships", [])), "types": {c["type"] for c in cands if c.get("preferred")},
            "has_range": any(c["type"] == "DATE_RANGE" and c.get("preferred") for c in cands),
            "n_filters": sum(1 for c in cands if c.get("preferred") and (
                c["type"] in FILTER_VALUE_TYPES
                or (c["type"] == "ATTRIBUTE" and (c.get("normalized_value") or {}).get("type") == "BOOLEAN"))),
            "entity_attrs": {c["metadata"].get("attribute") for c in cands
                             if c.get("preferred") and c["type"] == "ENTITY"} - {None},
            "entity_labels": {c["metadata"].get("label") for c in cands if c.get("preferred")
                              and c["type"] == "ENTITY" and not c["metadata"].get("attribute")} - {None},
            "disjunction": bool(_DISJUNCTION.search(ctx.get("working") or ctx.get("question") or "")),
            "grouping": bool(_GROUPING.search(ctx.get("working") or ctx.get("question") or "")),
            "distinct": bool(_DISTINCT.search(ctx.get("working") or ctx.get("question") or "")),
            "n_projected": projected_mentions(cands),
            "needed_joins": needed_joins(state, ctx)}


def effective_label(state: State, prod: Any) -> str:
    """Étiquette AST de la production, ou celle de l'unique règle qu'elle développe (`Body ::= Proj(s)` -> Project)."""
    if prod.label:
        return prod.label
    rules = [s for s in prod.symbols if s.is_rule]
    if len(rules) == 1 and len(prod.symbols) == 1:
        alts = state.grammar.grammar.rules.get(rules[0].value, [])
        labels = {p.label for p in alts}
        if len(labels) == 1 and None not in labels:  # toutes les alternatives produisent le même nœud
            return labels.pop()  # type: ignore[return-value]
    return ""


def projected_mentions(cands: list[dict[str, Any]]) -> int:
    """Attributs nommés avant la première entité (« les identifiants des commandes ») : colonnes à afficher.
    Plusieurs liens sur un même fragment comptent pour un."""
    starts = [c["start"] for c in cands if c.get("preferred") and c["type"] == "TABLE"]
    if not starts:
        return 0
    first = min(starts)
    return len({(c["start"], c["end"]) for c in cands if c.get("preferred") and c["type"] == "ATTRIBUTE"
                and c["end"] <= first})


def needed_joins(state: State, ctx: Mapping[str, Any]) -> int:
    """Jointures nécessaires pour relier les tables nommées ou impliquées de la question : nombre de tables de l'union
    des plus courts chemins (graphe UML) depuis la première table, moins un."""
    schema = state.context.sources.get("schema") if state is not None else None
    cands = [c for c in ctx.get("candidates", []) if c.get("preferred")]
    tables = list(dict.fromkeys(
        [t for t in ctx.get("tables", [])]
        + [c["normalized_value"].get("target") for c in cands if c["type"] == "RELATIONSHIP"]
        + [(c.get("metadata") or {}).get("table") for c in cands if c["type"] == "ENTITY"]
        + [(c.get("normalized_value") or {}).get("table") for c in cands if c["type"] == "ATTRIBUTE"]))
    tables = [t for t in tables if t]
    if schema is None or len(tables) < 2:
        return 0
    adj: dict[str, set[str]] = {e.name: set() for e in schema.entities}
    for r in schema.relationships:
        if r.source in adj and r.target in adj:
            adj[r.source].add(r.target)
            adj[r.target].add(r.source)
    nodes = {tables[0]}
    for goal in tables[1:]:
        prev: dict[str, str | None] = {tables[0]: None}
        queue = [tables[0]]
        while queue and goal not in prev:
            u = queue.pop(0)
            for v in sorted(adj.get(u, ())):
                if v not in prev:
                    prev[v] = u
                    queue.append(v)
        node: str | None = goal if goal in prev else None
        while node is not None:
            nodes.add(node)
            node = prev[node]
    return len(nodes) - 1


def same_value(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    return str(a).casefold() == str(b).casefold()
