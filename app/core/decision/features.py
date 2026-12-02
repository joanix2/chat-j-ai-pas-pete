"""Encodage numérique des décisions pour les modèles appris.

Principes :
- l'entrée d'un modèle à l'étape t se reconstruit entièrement depuis l'état symbolique courant (trajectoire,
  nœuds, grammaire) et le contexte de la question : un modèle est donc sans état et compatible avec les retours
  arrière du moteur ;
- aucune caractéristique ne dépend du nom d'une table ou d'une colonne (seulement de preuves *relatives* à la
  question : « mentionné », « type compatible », ...), afin que la généralisation à un schéma inédit soit mesurable ;
- seuls les opérateurs et agrégats (vocabulaire fermé) sont hachés par leur nom.

Dimensions : `S_DIM` (étape), `D_DIM` (action), `Q_DIM` (question).
"""
from __future__ import annotations

import math
import re
import zlib
from typing import Any, Protocol, Sequence

import numpy as np

from ..transition import Action, State
from .heuristic import ATTRIBUTE_INPUT_TYPES, PROVIDER_INPUT_TYPES, HeuristicDecisionModel

S_DIM = 20
D_DIM = 60
BOW_DIM = 32
Q_SYM_DIM = 16
Q_DIM = BOW_DIM + Q_SYM_DIM
_WORD = re.compile(r"[\wéèêàâîôûçùœ'-]+", re.I)
_KINDS = 8
_TYPES = 8


def _h(text: str, n: int) -> int:
    return zlib.crc32(text.encode("utf-8")) % n


# -- encodeur de question -----------------------------------------------------------------------------------
class QuestionEncoder(Protocol):
    name: str
    dim: int

    def encode(self, context: dict[str, Any]) -> np.ndarray: ...


def symbolic_summary(ctx: dict[str, Any]) -> np.ndarray:
    """Résumé de 16 valeurs du contexte symbolique (comptes bornés, indicateurs)."""
    facts = HeuristicDecisionModel(ctx)._facts(None)  # type: ignore[arg-type]
    cands = [c for c in ctx.get("candidates", []) if c.get("preferred")]

    def n(t: str) -> int:
        return sum(1 for c in cands if c["type"] == t)

    ops = facts["ops"]
    v = [min(len(facts["tables"]), 3) / 3, min(len(facts["attributes"]), 3) / 3,
         *[1.0 if x in facts["aggs"] else 0.0 for x in ("AVG", "SUM", "COUNT", "MAX", "MIN")],
         1.0 if facts["has_range"] else 0.0, min(facts["n_filters"], 3) / 3, 1.0 if facts["grouping"] else 0.0,
         min(len(ops), 3) / 3, 1.0 if ops & {"GT", "GTE", "LT", "LTE"} else 0.0, min(n("MONEY"), 2) / 2,
         min(n("DATE") + n("DATE_RANGE"), 2) / 2, min(n("ENTITY"), 2) / 2,
         min(n("INTEGER") + n("DECIMAL"), 2) / 2]
    return np.array(v, dtype=np.float32)


class HashingEncoder:
    """Encodeur léger sans téléchargement : sac de mots haché (signé) sur les mots *non liés au schéma ni extraits*,
    plus le résumé symbolique. C'est le repli quand un encodeur externe (Liquid AI) n'est pas disponible."""

    name = "hashing"
    dim = Q_DIM

    def encode(self, context: dict[str, Any]) -> np.ndarray:
        text = context.get("question") or context.get("working") or ""
        covered = [(c["start"], c["end"]) for c in context.get("candidates", []) if c.get("preferred")]
        bow = np.zeros(BOW_DIM, dtype=np.float32)
        for m in _WORD.finditer(text):
            if any(s <= m.start() < e for s, e in covered):
                continue
            w = m.group(0).lower()
            bow[_h(w, BOW_DIM)] += 1.0 if _h("s" + w, 2) else -1.0
        norm = float(np.linalg.norm(bow))
        if norm:
            bow /= norm
        return np.concatenate([bow, symbolic_summary(context)])


# -- encodage des étapes ----------------------------------------------------------------------------------
class Featurizer:
    """Construit (état d'étape, actions candidates, historique) depuis un `State` et le contexte de la question."""

    def __init__(self, context: dict[str, Any], encoder: QuestionEncoder | None = None):
        self.context = context
        self.encoder = encoder or HashingEncoder()
        self._facts = HeuristicDecisionModel(context)._facts(None)  # type: ignore[arg-type]
        self._z: np.ndarray | None = None

    @property
    def z(self) -> np.ndarray:
        if self._z is None:
            self._z = self.encoder.encode(self.context).astype(np.float32)
        return self._z

    def step_vector(self, state: State, action: Action, k: int) -> np.ndarray:
        """État de l'étape k (0-indexée) : numéro d'étape, profondeur et règle du nœud décidé, type de décision."""
        node = state.nodes[action.node_id]
        v = np.zeros(S_DIM, dtype=np.float32)
        v[0] = min(k, 40) / 40
        v[1] = min(node.depth / max(state.max_depth, 1), 1.0)
        v[2] = 1.0 if action.kind == "candidate" else 0.0
        v[3 + _h(node.symbol, S_DIM - 3)] = 1.0
        return v

    def action_vector(self, state: State, a: Action) -> np.ndarray:
        f = self._facts
        v = np.zeros(D_DIM, dtype=np.float32)
        if a.kind == "production":
            prod = state.grammar.grammar.production(a.production_id or "")
            v[0] = 1.0
            v[2 + _h((prod.label or prod.id).upper(), 16)] = 1.0
            paths = [s.value for s in prod.symbols if s.provider and s.value in PROVIDER_INPUT_TYPES]
            if paths:
                v[18] = sum(1 for p in paths if f["types"] & set(PROVIDER_INPUT_TYPES[p])) / len(paths)
            v[19] = math.log1p(1.0 if prod.weight is None else prod.weight) / 3
            v[20] = min(sum(1 for s in prod.symbols if s.provider), 4) / 4
            v[21] = min(len(prod.symbols), 8) / 8
            return v
        v[1] = 1.0
        c = a.candidate
        if c is None:
            return v
        md = c.metadata
        v[22 + _h(c.kind or "", _KINDS)] = 1.0
        v[30 + _h(c.type or "", _TYPES)] = 1.0
        if c.kind in ("comparator", "operator", "aggregate"):
            v[38 + _h(c.name, 8)] = 1.0
        if "input_id" in md:
            v[46] = 1.0
            v[47] = 1.0 if md.get("preferred") else 0.0
            v[48] = 0.0 if md.get("preferred") else 1.0
            return v
        if c.kind == "table":
            v[49] = 1.0 if c.name in f["tables"] else 0.0
        elif c.kind == "attribute":
            q = md.get("qualified")
            v[50] = 1.0 if q in f["attributes"] else 0.0
            v[51] = 1.0 if md.get("table") in f["tables"] else 0.0
            v[52] = 1.0 if f["types"] & set(ATTRIBUTE_INPUT_TYPES.get(c.type or "", ())) else 0.0
            v[53] = 1.0 if md.get("semantic_type") in f["types"] else 0.0
            v[54] = 1.0 if q in f["entity_attrs"] else 0.0
            v[55] = 1.0 if (md.get("primary_key") or md.get("foreign_key")) and q not in f["attributes"] else 0.0
        elif c.kind in ("comparator", "operator"):
            v[56] = 1.0 if c.name in f["ops"] else 0.0
        elif c.kind == "aggregate":
            v[57] = 1.0 if c.name in f["aggs"] else 0.0
        elif c.kind == "value" and "value" in md:
            from .heuristic import _same_value
            v[58] = 1.0 if any(_same_value(md["value"], x) for x in f["values"]) else 0.0
        return v

    def history(self, state: State) -> np.ndarray:
        """Matrice (k, S_DIM + D_DIM) des entrées passées : [état de l'étape i ; action choisie à l'étape i-1]."""
        rows = []
        prev = np.zeros(D_DIM, dtype=np.float32)
        for i, a in enumerate(state.trajectory):
            rows.append(np.concatenate([self.step_vector(state, a, i), prev]))
            prev = self.action_vector(state, a)
        return np.stack(rows) if rows else np.zeros((0, S_DIM + D_DIM), dtype=np.float32)

    def current(self, state: State, actions: Sequence[Action]) -> tuple[np.ndarray, np.ndarray]:
        """(entrée de l'étape courante, matrice des actions (n, D_DIM))."""
        k = len(state.trajectory)
        prev = self.action_vector(state, state.trajectory[-1]) if k else np.zeros(D_DIM, dtype=np.float32)
        x = np.concatenate([self.step_vector(state, actions[0], k), prev])
        return x, np.stack([self.action_vector(state, a) for a in actions])
