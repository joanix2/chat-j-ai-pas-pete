"""Modèle de décision heuristique : exploite le contexte symbolique d'une question en langage naturel.

Les facteurs ci-dessous sont des *préférences* multiplicatives, jamais des contraintes : le modèle ne choisit
qu'entre des actions déjà valides (masquées par le moteur), donc aucune heuristique ne peut contourner une
contrainte grammaticale. Les facteurs sont des règles explicites et documentées (pas des probabilités).
"""
from __future__ import annotations

import random
import re
from typing import Any, Mapping, Sequence

from ..providers.base import Candidate
from ..transition import Action, State
from .models import DecisionModel, _require, normalize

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
    "input.orderings": ("ORDER",), "input.limited_orderings": ("ORDER",), "input.unlimited_orderings": ("ORDER",),
    "input.order_limits": ("ORDER",), "input.counted_orderings": ("ORDER",),
}


FILTER_VALUE_TYPES = ("INTEGER", "DECIMAL", "MONEY", "PERCENT", "QUANTITY", "DURATION", "DATE", "DATE_RANGE", "TIME",
                      "BOOLEAN", "ENTITY", "TEXT")
_GROUPING = re.compile(r"\b(par|chaque|each|every|per|by)\b", re.I)
# « for each singer name », « for different number of cylinders », « per year » : regroupement sur ce qui suit
_GROUP_CUE = re.compile(r"\b(?:for\s+(?:each|every|different|all\s+different)|each|every|per|pour\s+chaque|chaque|par)"
                        r"\s+(?:(?:of\s+)?the\s+)?", re.I)
_DISJUNCTION = re.compile(r"\b(ou|or)\b", re.I)
# étiquette d'entité nommée -> types sémantiques d'attribut (« Martin » (PER) -> nom de personne)
ENTITY_SEMANTICS = {"PER": ("PERSON", "NAME"), "LOC": ("CITY", "COUNTRY", "LOCATION", "ADDRESS"),
                    "ORG": ("ORGANIZATION", "COMPANY")}
_DISTINCT = re.compile(r"\b(doublons?|distincts?|distinctes?|différents|différentes|uniques?|distinct)\b", re.I)


class HeuristicDecisionModel(DecisionModel):
    """Préférences explicites tirées de la question. `distribution` renvoie les poids normalisés : c'est la
    distribution de tirage du mode non glouton, pas une probabilité calibrée."""

    name = "heuristic"
    conditioned = True

    def __init__(self, input_context: Mapping[str, Any] | None = None, seed: int | None = None, greedy: bool = False,
                 strength: float = 4.0, default_weight: float = 1.0) -> None:
        """`input_context` : `Analysis.context` ; à défaut, lu dans `state.context.sources["input"]`.
        `strength` : facteur appliqué aux éléments appuyés par la question ; `greedy` : choix du meilleur poids."""
        if strength < 1:
            raise ValueError("strength >= 1 requis")
        self._ctx = input_context
        self.strength = strength
        self.greedy = greedy
        self.default_weight = default_weight
        self._rng = random.Random(seed)

    # -- faits tirés de la question -------------------------------------------------------------------------
    def _facts(self, state: State) -> dict[str, Any]:
        ctx = self._ctx if self._ctx is not None else state.context.sources.get("input") or {}
        cands = ctx.get("candidates", [])
        preferred = {c["id"] for c in cands if c.get("preferred")}
        values = []
        for v in ctx.get("values", []):
            values.append(v["value"]["amount"] if v["type"] == "MONEY" and isinstance(v["value"], dict) else
                          v["value"]["value"] if isinstance(v["value"], dict) and "value" in v["value"] else v["value"])
        return {"tables": set(ctx.get("tables", [])), "attributes": set(ctx.get("attributes", [])),
                "ops": set(ctx.get("operators", [])), "aggs": set(ctx.get("aggregations", [])),
                "values": values, "preferred": preferred, "relationships": set(ctx.get("relationships", [])), "types": {c["type"] for c in cands if c.get("preferred")},
                "all_types": {c["type"] for c in cands},
                "counted": any(c["type"] == "ORDER" and c.get("preferred")
                               and (c.get("normalized_value") or {}).get("counted") for c in cands),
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
                "group_target": _group_targets(cands, ctx.get("working") or ctx.get("question") or ""),
                "distinct": bool(_DISTINCT.search(ctx.get("working") or ctx.get("question") or "")),
                "n_projected": _projected_mentions(cands, ctx.get("working") or ctx.get("question") or ""),
                "n_projected_aggs": _projected_aggregates(cands, ctx.get("working") or ctx.get("question") or ""),
                "needed_joins": _needed_joins(state, ctx)}

    # -- facteurs ------------------------------------------------------------------------------------------------
    def factors(self, state: State, a: Action, facts: dict[str, Any] | None = None) -> list[tuple[str, float]]:
        facts = facts or self._facts(state)
        s = self.strength
        out: list[tuple[str, float]] = []
        if a.kind == "production":
            prod = state.grammar.grammar.production(a.production_id or "")
            out.append(("poids de la grammaire", self.default_weight if prod.weight is None else prod.weight))
            label = _effective_label(state, prod).upper()
            if label in facts["ops"] or label in facts["aggs"]:
                out.append((f"production « {prod.label} » nommée dans la question", s))
            paths = [sym.value for sym in prod.symbols if sym.provider and sym.value in PROVIDER_INPUT_TYPES]
            fed = [p for p in paths if facts["types"] & set(PROVIDER_INPUT_TYPES[p])]
            if fed and len(fed) == len(paths):
                out.append((f"alimentée par {len(fed)} famille(s) de candidats de la question", (s / 2) ** len(fed)))
            low = label.lower()
            if low in ("between", "betweendates") and facts["has_range"]:
                out.append(("période détectée", s))
            if low in ("aggregate", "summary") and facts["aggs"]:
                out.append(("agrégation détectée", s))
            if low == "summary" and facts["group_target"]:
                out.append(("« pour chaque X » : agrégat par groupe, pas global", 1 / (s * s)))
            if facts["aggs"] == {"COUNT"} and low in ("countall", "aggregate"):
                # « combien de commandes » : on compte des lignes, pas les valeurs d'une colonne non nommée
                out.append(("comptage de lignes", s) if low == "countall" else ("aucune colonne à agréger", 1 / s))
            if low in ("sort", "limit"):
                if "ORDER" in facts["types"]:
                    out.append(("tri demandé (superlatif, « ordered by »)", s * s))
                elif "ORDER" not in facts["all_types"]:
                    out.append(("aucun tri demandé", 0.05))
            if low == "rankgroups":
                out.append(("classement par nombre de lignes (« the most flights »)", s * s) if facts["counted"]
                           else ("aucun classement par comptage", 0.05))
            if low == "group":
                out.append(("regroupement demandé (« par », « chaque »)", s) if facts["grouping"]
                           else ("aucun mot de regroupement", 0.2))
                if facts["group_target"]:
                    out.append(("« pour chaque » suivi d'un attribut ou d'une entité nommée", s * s))
            if low == "filter" and facts["n_filters"]:
                out.append(("valeur ou période à filtrer", s))
            if low == "and":
                out.append(("au moins deux conditions possibles", s ** 3) if facts["n_filters"] >= 2
                           else ("une seule condition possible", 0.2))
                if facts["disjunction"]:
                    out.append(("« ou » dans la question", 1 / s ** 2))
            if low == "or":
                out.append(("« ou » entre deux conditions", s ** 4) if facts["disjunction"] and facts["n_filters"] >= 2
                           else ("aucune disjonction", 0.01))
            if low == "project":
                extra = facts["n_projected"] - facts["n_projected_aggs"]
                out.append(("attribut nommé avant l'entité (« les noms des clients ») : projection", s * s) if extra > 0
                           else ("projection non demandée explicitement", 0.5))
                if facts["distinct"]:
                    out.append(("« sans doublons » : projection à placer sous Distinct", 1 / s))
            if low == "columns":
                k = sum(1 for sym in prod.symbols if sym.provider)
                want = max(facts["n_projected"] - facts["n_projected_aggs"], 1)
                out.append((f"{k} colonne(s) projetée(s), {want} nommée(s)", s if k == want else 1 / s))
            if low == "distinct":
                out.append(("« sans doublons » demandé", s * s) if facts["distinct"] else ("doublons non mentionnés", 0.1))
            if low == "join":
                done = sum(1 for a in state.history if a.kind == "production"
                           and (state.grammar.grammar.production(a.production_id or "").label or "") == "Join")
                out.append((f"jointures nécessaires : {facts['needed_joins']} (déjà {done})", s * s)
                           if done < facts["needed_joins"] else ("aucune autre jointure nécessaire", 1 / s))
            return out
        c = a.candidate
        if c is None:
            return [("poids par défaut", self.default_weight)]
        out.append(("poids par défaut", self.default_weight))
        md = c.metadata
        if "input_id" in md:
            if md.get("implied"):
                out.append(("table impliquée (rôle ou valeur), non nommée", 1.0))
            else:
                out.append(("candidat de la question " + ("retenu" if md.get("preferred") else "alternatif"),
                            s if md.get("preferred") else 0.5))
            if c.kind == "attribute" and md.get("table") in facts["tables"]:
                out.append(("attribut d'une table nommée dans la question", s * s))
            if c.kind == "attribute" and md.get("qualified") in facts["group_target"]:
                out.append(("attribut qui suit « pour chaque » (clé de regroupement)", s))
            return out
        if c.kind == "table" and c.name in facts["tables"]:
            out.append(("table mentionnée", s))
        elif c.kind == "join_condition" and facts["relationships"]:
            if md.get("relationship") in facts["relationships"]:
                out.append(("rôle d'association mentionné", s * s))
            else:
                out.append(("autre rôle d'association mentionné", 1 / s))
        elif c.kind == "attribute":
            q = md.get("qualified")
            if q in facts["attributes"]:
                out.append(("attribut mentionné", s))
            elif md.get("table") in facts["tables"]:
                out.append(("attribut d'une table mentionnée", s / 2))
            if facts["types"] & set(ATTRIBUTE_INPUT_TYPES.get(c.type or "", ())):
                out.append(("type compatible avec une valeur extraite", 1.5))
            if any(md.get("semantic_type") in ENTITY_SEMANTICS.get(l, ()) for l in facts["entity_labels"]):
                out.append(("entité nommée du même genre que l'attribut (" + md["semantic_type"] + ")", s))
            if md.get("semantic_type") in facts["types"]:
                out.append(("sémantique de l'attribut (" + md["semantic_type"] + ") = type de valeur extrait", s))
            if q in facts["entity_attrs"]:
                out.append(("attribut de l'entité reconnue", s))
            if (md.get("primary_key") or md.get("foreign_key")) and q not in facts["attributes"]:
                out.append(("clé technique non mentionnée", 0.3))
            prof = md.get("profile")
            if prof and any(isinstance(v, (int, float)) and not isinstance(v, bool) and prof["min"] <= v <= prof["max"]
                            for v in facts["values"]):
                out.append(("valeur de la question dans la plage de la colonne (contenu de la base)", 1.5))
        elif c.kind in ("comparator", "operator") and c.name in facts["ops"]:
            out.append(("opérateur mentionné", s))
        elif c.kind == "aggregate" and c.name in facts["aggs"]:
            out.append(("agrégation mentionnée", s))
        elif c.kind == "value" and "value" in md and any(_same_value(md["value"], v) for v in facts["values"]):
            out.append(("valeur présente dans la question", s))
        return out

    def weight(self, state: State, a: Action, facts: dict[str, Any] | None = None) -> float:
        w = 1.0
        for _, f in self.factors(state, a, facts):
            w *= f
        return max(w, 0.0)

    def explain(self, state: State, actions: Sequence[Action]) -> list[dict[str, Any]]:
        facts = self._facts(state)
        return [{"action": a.id, "label": a.label, "weight": self.weight(state, a, facts),
                 "factors": [{"reason": r, "factor": f} for r, f in self.factors(state, a, facts)]} for a in actions]

    def distribution(self, state: State, available_actions: Sequence[Action]) -> list[float] | None:
        actions = _require(available_actions)
        facts = self._facts(state)
        return normalize([self.weight(state, a, facts) for a in actions])

    def select(self, state: State, available_actions: Sequence[Action]) -> Action:
        actions = _require(available_actions)
        facts = self._facts(state)
        w = [self.weight(state, a, facts) for a in actions]
        if sum(w) <= 0:
            return self._rng.choice(actions)
        if self.greedy:
            return actions[max(range(len(actions)), key=lambda i: (w[i], -i))]
        return self._rng.choices(actions, weights=w, k=1)[0]


def _effective_label(state: State, prod: Any) -> str:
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


def _group_targets(cands: list[dict[str, Any]], text: str) -> set[str]:
    """Attributs ou entités nommés juste après un mot de regroupement (« each student id ») : `Table.col` ou `Table`."""
    ends = [m.end() for m in _GROUP_CUE.finditer(text)]
    out = set()
    for c in cands:
        if c.get("preferred") and c["type"] in ("ATTRIBUTE", "TABLE") and any(0 <= c["start"] - e <= 1 for e in ends):
            md = c["metadata"]
            out.add(md.get("qualified") or md.get("table") or c["raw_text"])
    return out


_VALUE_TYPES = ("TEXT", "ENTITY", "INTEGER", "DECIMAL", "MONEY", "QUANTITY", "PERCENT", "DATE", "DATE_RANGE")
_BEFORE_VALUE = re.compile(r"^\s*(?:named|called|is|are|was|of|equals?(?: to)?|=|:)?\s*[\"'“«]?\s*$", re.I)


def _projected_mentions(cands: list[dict[str, Any]], text: str = "") -> int:
    """Attributs nommés avant la première entité (« les identifiants des commandes ») : colonnes à afficher. Sans
    entité nommée, le repère est la première valeur (« the template type code for template type description
    'Book' »). Un attribut collé à une valeur (« abbreviation 'UAL' ») est une condition, pas une colonne affichée.
    Plusieurs liens sur un même fragment comptent pour un."""
    pref = [c for c in cands if c.get("preferred")]
    tables = [c["start"] for c in pref if c["type"] == "TABLE"]
    values = [c["start"] for c in pref if c["type"] in _VALUE_TYPES]
    if not tables and not values:
        return 0
    first = min(tables) if tables else min(values)

    def filters(c: dict[str, Any]) -> bool:
        return any(0 <= v - c["end"] <= 14 and _BEFORE_VALUE.match(text[c["end"]:v]) for v in values)

    return len({(c["start"], c["end"]) for c in pref if c["type"] == "ATTRIBUTE" and c["end"] <= first
                and not (text and filters(c))})


_COORDINATED = re.compile(r"(?:\band|,)\s+(?:\w+\s+){0,2}$", re.I)


def _projected_aggregates(cands: list[dict[str, Any]], text: str) -> int:
    """Agrégations affichées : nommées avant la première entité (« the average age of singers ») ou coordonnées à
    une colonne affichée (« the names of the singers and the number of concerts »). Une agrégation qui qualifie
    une ligne (« the stadium with the highest average attendance ») n'occupe pas de colonne."""
    starts = [c["start"] for c in cands if c.get("preferred") and c["type"] == "TABLE"]
    first = min(starts) if starts else float("inf")
    return len({(c["start"], c["end"]) for c in cands if c.get("preferred") and c["type"] == "AGGREGATION"
                and (c["end"] <= first or _COORDINATED.search(text[max(0, c["start"] - 40):c["start"]]))})


def _needed_joins(state: State, ctx: Mapping[str, Any]) -> int:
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


def _same_value(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    return str(a).casefold() == str(b).casefold()
