"""Modèles de décision, strictement séparés du moteur symbolique.

Un modèle ne fait que *choisir* parmi des actions déjà masquées par le moteur : il ne peut donc pas
contourner les contraintes. `NeuralDecisionModel` (appris) vit dans `learned.py`, `HeuristicDecisionModel` dans
`heuristic.py`.

Interface commune : `select(state, actions)` et, facultatif, `distribution(state, actions)` qui expose la
distribution de tirage du modèle (None si le modèle n'en a pas, comme le modèle manuel).
"""
from __future__ import annotations

import math
import random
from abc import ABC, abstractmethod
from typing import Mapping, Sequence

from ..transition import Action, State, TransitionError


class DecisionModel(ABC):
    name = "abstract"

    #: le modèle répond-il à une question (True) ou explore-t-il la grammaire au hasard (False) ?
    conditioned = False

    @abstractmethod
    def select(self, state: State, available_actions: Sequence[Action]) -> Action:
        """Choisit une action parmi `available_actions` (non vide)."""

    def distribution(self, state: State, available_actions: Sequence[Action]) -> list[float] | None:
        """Probabilités de tirage des actions (même ordre), ou None si le modèle n'en fournit pas."""
        return None


def normalize(weights: Sequence[float]) -> list[float]:
    total = float(sum(weights))
    if total <= 0:
        return [1 / len(weights)] * len(weights)
    return [w / total for w in weights]


def _require(actions: Sequence[Action]) -> list[Action]:
    if not actions:
        raise ValueError("aucune action disponible")
    return list(actions)


class RandomDecisionModel(DecisionModel):
    """Sélection uniforme."""

    name = "random"

    def __init__(self, seed: int | None = None):
        self._rng = random.Random(seed)

    def select(self, state: State, available_actions: Sequence[Action]) -> Action:
        return self._rng.choice(_require(available_actions))

    def distribution(self, state: State, available_actions: Sequence[Action]) -> list[float] | None:
        n = len(_require(available_actions))
        return [1 / n] * n


class WeightedDecisionModel(DecisionModel):
    """Sélection pondérée.

    Poids d'une action, par priorité : `weights[action.id]` ; pour une production, le poids déclaré
    dans la grammaire (`[3]`) ; pour un candidat, `weights["kind:<kind>"]` puis `weights["<kind>:<name>"]`
    ; sinon `default_weight`. Si tous les poids sont nuls, retombe sur un tirage uniforme.
    """

    name = "weighted"

    def __init__(self, weights: Mapping[str, float], seed: int | None = None, default_weight: float = 1.0):
        for key, w in {**weights, "<default>": default_weight}.items():
            if not math.isfinite(w) or w < 0:
                raise ValueError(f"poids invalide pour {key} : {w}")
        self.weights = dict(weights)
        self.default_weight = default_weight
        self._rng = random.Random(seed)

    def weight_of(self, state: State, a: Action) -> float:
        if a.id in self.weights:
            return self.weights[a.id]
        if a.kind == "production":
            declared = state.grammar.grammar.production(a.production_id or "").weight
            return self.default_weight if declared is None else declared
        c = a.candidate
        if c is not None:
            for key in (f"{c.kind}:{c.name}", f"kind:{c.kind}"):
                if key in self.weights:
                    return self.weights[key]
        return self.default_weight

    def select(self, state: State, available_actions: Sequence[Action]) -> Action:
        actions = _require(available_actions)
        w = [self.weight_of(state, a) for a in actions]
        if sum(w) <= 0:
            return self._rng.choice(actions)
        return self._rng.choices(actions, weights=w, k=1)[0]

    def distribution(self, state: State, available_actions: Sequence[Action]) -> list[float] | None:
        return normalize([self.weight_of(state, a) for a in _require(available_actions)])


class ManualDecisionRequired(TransitionError):
    """Le modèle manuel n'a plus de choix prédéfini : la décision doit venir de l'utilisateur."""


class ManualDecisionModel(DecisionModel):
    """Décisions fournies à l'avance (liste d'identifiants d'actions), consommées dans l'ordre."""

    name = "manual"

    def __init__(self, choices: Sequence[str] = ()):
        self._choices = list(choices)
        self._i = 0

    def select(self, state: State, available_actions: Sequence[Action]) -> Action:
        actions = _require(available_actions)
        if self._i >= len(self._choices):
            raise ManualDecisionRequired("décision manuelle requise")
        wanted = self._choices[self._i]
        for a in actions:
            if a.id == wanted:
                self._i += 1
                return a
        raise TransitionError(f"choix manuel « {wanted} » non disponible (disponibles : "
                              f"{', '.join(a.id for a in actions)})")


class ProductDecisionModel(DecisionModel):
    """Combinaison log-linéaire de modèles : p(a) ∝ Π p_i(a)^w_i, sur les seules actions autorisées.
    Sert à combiner règles et modèle de décision appris (« rules + reader »). Pas de calibration propre : aucune
    abstention n'est déclarée (celle du lecteur ne s'applique pas à la distribution combinée)."""

    conditioned = True

    def __init__(self, parts: Sequence[tuple[DecisionModel, float]], greedy: bool = True, seed: int | None = None):
        self.parts = list(parts)
        self.greedy = greedy
        self._rng = random.Random(seed)
        self.name = "+".join(getattr(m, "name", "?") for m, _ in self.parts)

    def distribution(self, state: State, available_actions: Sequence[Action]) -> list[float] | None:
        actions = _require(available_actions)
        logp = [0.0] * len(actions)
        for model, w in self.parts:
            d = model.distribution(state, actions) or [1 / len(actions)] * len(actions)
            for i, p in enumerate(d):
                logp[i] += w * math.log(max(p, 1e-12))
        m = max(logp)
        return normalize([math.exp(x - m) for x in logp])

    def select(self, state: State, available_actions: Sequence[Action]) -> Action:
        actions = _require(available_actions)
        if len(actions) == 1:
            return actions[0]
        p = self.distribution(state, actions) or []
        if self.greedy:
            return actions[max(range(len(actions)), key=lambda i: p[i])]
        return self._rng.choices(actions, weights=p, k=1)[0]
