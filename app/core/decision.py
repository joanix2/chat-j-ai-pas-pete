"""Stratégies de décision, strictement séparées du moteur symbolique.

Un futur `NeuralDecisionModel` (encodeur Liquid AI, par exemple) n'a qu'à implémenter
`select(state, available_actions)` : l'état expose l'arbre partiel, les symboles en attente
et la trajectoire, et les actions fournies sont déjà masquées par le moteur.
"""
from __future__ import annotations

import math
import random
from abc import ABC, abstractmethod
from typing import Mapping, Sequence

from .transition import Action, State


class DecisionModel(ABC):
    @abstractmethod
    def select(self, state: State, available_actions: Sequence[Action]) -> Action:
        """Choisit une action parmi `available_actions` (non vide)."""


class RandomDecisionModel(DecisionModel):
    """Sélection uniforme."""

    def __init__(self, seed: int | None = None):
        self._rng = random.Random(seed)

    def select(self, state: State, available_actions: Sequence[Action]) -> Action:
        if not available_actions:
            raise ValueError("aucune action disponible")
        return self._rng.choice(list(available_actions))


class WeightedDecisionModel(DecisionModel):
    """Sélection pondérée par identifiant de production (poids par défaut : 1).

    Si toutes les actions disponibles ont un poids nul (masquage imposant une production
    pondérée à 0), la sélection retombe sur un tirage uniforme.
    """

    def __init__(self, weights: Mapping[str, float], seed: int | None = None, default_weight: float = 1.0):
        for key, w in {**weights, "<default>": default_weight}.items():
            if not math.isfinite(w) or w < 0:
                raise ValueError(f"poids invalide pour {key} : {w}")
        self.weights = dict(weights)
        self.default_weight = default_weight
        self._rng = random.Random(seed)

    def select(self, state: State, available_actions: Sequence[Action]) -> Action:
        if not available_actions:
            raise ValueError("aucune action disponible")
        actions = list(available_actions)
        w = [self.weights.get(a.production_id, self.default_weight) for a in actions]
        if sum(w) <= 0:
            return self._rng.choice(actions)
        return self._rng.choices(actions, weights=w, k=1)[0]
