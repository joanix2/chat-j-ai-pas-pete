"""Recherche symbolique en faisceau (beam search) sur le graphe de transitions.

Chaque hypothèse est un état partiel et la somme des log-probabilités de ses décisions selon le modèle (n'importe quel
`DecisionModel` qui expose `distribution`). À chaque pas, toutes les hypothèses sont développées sur leurs seules
transitions autorisées ; les `width` meilleures sont gardées. Une impasse (aucune transition) élimine l'hypothèse :
c'est le retour arrière du beam. Les dérivations complètes sont renvoyées par score décroissant, avec leurs étapes au
format de `run_derivation`, pour être validées puis re-classées par le pipeline.
"""
from __future__ import annotations

import heapq
import math
from typing import Any

from ..generator import DecisionStep, _Frame, _steps
from ..transition import LimitsError, State, TransitionEngine, TransitionError
from .models import DecisionModel


def beam_search(engine: TransitionEngine, grammar: Any, model: DecisionModel, width: int = 4,
                max_steps: int = 200) -> list[tuple[State, list[DecisionStep], float]]:
    beam: list[tuple[float, State, list[_Frame]]] = [(0.0, engine.initial_state(grammar), [])]
    finished: list[tuple[float, State, list[_Frame]]] = []
    for _ in range(max_steps):
        if not beam:
            break
        children: list[tuple[float, int, State, list[_Frame]]] = []
        tie = 0
        for logp, state, frames in beam:
            actions, forbidden = engine.available_actions_and_forbidden(state)
            if not actions:
                continue
            dist = model.distribution(state, actions) or [1 / len(actions)] * len(actions)
            for a, p in zip(actions, dist):
                if p <= 0:
                    continue
                try:
                    child = engine.transition(state, a)
                except (LimitsError, TransitionError):
                    continue
                fr = _Frame(state, list(actions), list(forbidden), selected=a,
                            probabilities=[round(x, 6) for x in dist])
                tie += 1
                children.append((logp + math.log(p), tie, child, frames + [fr]))
        best = heapq.nlargest(width, children, key=lambda c: c[0])
        beam = []
        for logp, _, child, frames in best:
            (finished if engine.is_terminal(child) else beam).append((logp, child, frames))
        if len(finished) >= width:
            break
    finished.sort(key=lambda f: -f[0])
    return [(state, _steps(engine, frames, state), logp) for logp, state, frames in finished[:width]]
