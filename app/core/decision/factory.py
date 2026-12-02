"""Construction des modèles de décision par nom (API, benchmarks)."""
from __future__ import annotations

from typing import Any, Callable

from .heuristic import HeuristicDecisionModel
from .models import DecisionModel, RandomDecisionModel, WeightedDecisionModel

MODEL_NAMES = ("random", "weighted", "heuristic", "neural")


def build_factory(name: str, weights: dict[str, float] | None = None, input_context: dict[str, Any] | None = None,
                  greedy: bool = False, neural_id: str | None = None) -> Callable[[int], DecisionModel]:
    """Retourne `seed -> modèle`. Lève `ValueError` si le modèle demandé n'est pas utilisable."""
    weights = weights or {}
    if name == "random":
        return lambda seed: RandomDecisionModel(seed)
    if name == "weighted":
        return lambda seed: WeightedDecisionModel(weights, seed)
    if name == "heuristic":
        return lambda seed: HeuristicDecisionModel(input_context, seed=seed, greedy=greedy)
    if name == "neural":
        from . import learned
        return learned.factory(neural_id, input_context, greedy)
    raise ValueError(f"modèle de décision inconnu : {name}")
