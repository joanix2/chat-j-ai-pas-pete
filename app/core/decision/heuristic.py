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
from .models import DecisionModel, _require

# Compatibilité attribut (type de colonne) -> types d'entrée plausibles
ATTRIBUTE_INPUT_TYPES: dict[str, tuple[str, ...]] = {
    "INTEGER": ("INTEGER",), "FLOAT": ("DECIMAL", "INTEGER", "MONEY", "QUANTITY"), "TEXT": ("ENTITY", "TEXT"),
    "BOOLEAN": ("BOOLEAN",), "DATE": ("DATE", "DATE_RANGE"), "DATETIME": ("DATE", "DATE_RANGE", "TIME"),
}
PROVIDER_INPUT_TYPES: dict[str, tuple[str, ...]] = {
    "input.dates": ("DATE", "TIME"), "input.date_ranges": ("DATE_RANGE",), "input.quantities": ("QUANTITY",),
    "input.money": ("MONEY",), "input.numbers": ("INTEGER", "DECIMAL"), "input.integers": ("INTEGER",),
    "input.tables": ("TABLE",), "input.attributes": ("ATTRIBUTE",), "input.aggregations": ("AGGREGATION",),
    "input.comparators": ("OPERATOR",), "input.arithmetic": ("OPERATOR",), "input.operators": ("OPERATOR",),
    "input.entities": ("ENTITY",),
}


FILTER_VALUE_TYPES = ("INTEGER", "DECIMAL", "MONEY", "PERCENT", "QUANTITY", "DURATION", "DATE", "DATE_RANGE", "TIME",
                      "BOOLEAN", "ENTITY")
_GROUPING = re.compile(r"\b(par|chaque|each|every|per|by)\b", re.I)


class HeuristicDecisionModel(DecisionModel):
    name = "heuristic"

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
                "values": values, "preferred": preferred, "types": {c["type"] for c in cands if c.get("preferred")},
                "has_range": any(c["type"] == "DATE_RANGE" and c.get("preferred") for c in cands),
                "n_filters": sum(1 for c in cands if c.get("preferred") and c["type"] in FILTER_VALUE_TYPES),
                "entity_attrs": {c["metadata"].get("attribute") for c in cands
                                 if c.get("preferred") and c["type"] == "ENTITY"} - {None},
                "grouping": bool(_GROUPING.search(ctx.get("working") or ctx.get("question") or ""))}

    # -- facteurs ------------------------------------------------------------------------------------------------
    def factors(self, state: State, a: Action, facts: dict[str, Any] | None = None) -> list[tuple[str, float]]:
        facts = facts or self._facts(state)
        s = self.strength
        out: list[tuple[str, float]] = []
        if a.kind == "production":
            prod = state.grammar.grammar.production(a.production_id or "")
            out.append(("poids de la grammaire", self.default_weight if prod.weight is None else prod.weight))
            label = (prod.label or "").upper()
            if label in facts["ops"] or label in facts["aggs"]:
                out.append((f"production « {prod.label} » nommée dans la question", s))
            paths = [sym.value for sym in prod.symbols if sym.provider and sym.value in PROVIDER_INPUT_TYPES]
            fed = [p for p in paths if facts["types"] & set(PROVIDER_INPUT_TYPES[p])]
            if fed and len(fed) == len(paths):
                out.append((f"alimentée par {len(fed)} famille(s) de candidats de la question", (s / 2) ** len(fed)))
            low = (prod.label or "").lower()
            if low == "between" and facts["has_range"]:
                out.append(("période détectée", s))
            if low in ("aggregate", "summary") and facts["aggs"]:
                out.append(("agrégation détectée", s))
            if low == "group":
                out.append(("regroupement demandé (« par », « chaque »)", s) if facts["grouping"]
                           else ("aucun mot de regroupement", 0.2))
            if low == "filter" and facts["n_filters"]:
                out.append(("valeur ou période à filtrer", s))
            if low == "and":
                out.append(("au moins deux conditions possibles", s ** 3) if facts["n_filters"] >= 2
                           else ("une seule condition possible", 0.2))
            if low == "project":
                out.append(("projection non demandée explicitement", 0.5))
            if low == "join" and len(facts["tables"]) > 1:
                out.append(("plusieurs tables mentionnées", s))
            return out
        c = a.candidate
        if c is None:
            return [("poids par défaut", self.default_weight)]
        out.append(("poids par défaut", self.default_weight))
        md = c.metadata
        if "input_id" in md:
            out.append(("candidat de la question " + ("retenu" if md.get("preferred") else "alternatif"),
                        s if md.get("preferred") else 0.5))
            return out
        if c.kind == "table" and c.name in facts["tables"]:
            out.append(("table mentionnée", s))
        elif c.kind == "attribute":
            q = md.get("qualified")
            if q in facts["attributes"]:
                out.append(("attribut mentionné", s))
            elif md.get("table") in facts["tables"]:
                out.append(("attribut d'une table mentionnée", s / 2))
            if facts["types"] & set(ATTRIBUTE_INPUT_TYPES.get(c.type or "", ())):
                out.append(("type compatible avec une valeur extraite", 1.5))
            if md.get("semantic_type") in facts["types"]:
                out.append(("sémantique de l'attribut (" + md["semantic_type"] + ") = type de valeur extrait", s))
            if q in facts["entity_attrs"]:
                out.append(("attribut de l'entité reconnue", s))
            if (md.get("primary_key") or md.get("foreign_key")) and q not in facts["attributes"]:
                out.append(("clé technique non mentionnée", 0.3))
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

    def select(self, state: State, available_actions: Sequence[Action]) -> Action:
        actions = _require(available_actions)
        facts = self._facts(state)
        w = [self.weight(state, a, facts) for a in actions]
        if sum(w) <= 0:
            return self._rng.choice(actions)
        if self.greedy:
            return actions[max(range(len(actions)), key=lambda i: (w[i], -i))]
        return self._rng.choices(actions, weights=w, k=1)[0]


def _same_value(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    return str(a).casefold() == str(b).casefold()
