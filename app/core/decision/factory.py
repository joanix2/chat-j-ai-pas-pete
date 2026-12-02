"""Construction des modèles de décision par nom : un seul point d'entrée pour l'API, le chat et les benchmarks."""
from __future__ import annotations

from typing import Any, Callable, Sequence

from .heuristic import HeuristicDecisionModel
from .models import DecisionModel, ManualDecisionModel, RandomDecisionModel, WeightedDecisionModel
from .backbones import READERS

MODEL_NAMES = ("random", "weighted", "heuristic", *READERS, "manual", "neural")

MODEL_INFO: dict[str, dict[str, Any]] = {
    "random": {"label": "RandomDecisionModel", "conditioned": False,
               "description": "Tirage uniforme parmi les actions autorisées (exploration de la grammaire)."},
    "weighted": {"label": "WeightedDecisionModel", "conditioned": False,
                 "description": "Tirage selon les poids de la grammaire ([n]) ou des pondérations fournies."},
    "heuristic": {"label": "HeuristicDecisionModel", "conditioned": True,
                  "description": "Règles explicites appuyées sur la question analysée (enseignant des modèles appris)."},
    "liquid": {"label": "LiquidReaderDecisionModel", "conditioned": True,
               "description": "Lecteur gelé LFM2.5-Encoder-230M (Liquid AI) + tête de choix sur les actions autorisées "
                              "(style Laya/Jev) : probabilités calibrées, ensemble conforme (alpha 0.01 par décision), abstention."},
    "camembert": {"label": "CamemBERTReaderDecisionModel", "conditioned": True,
                  "description": "Lecteur français CamemBERT gelé + tête apprise sur les actions autorisées ; "
                                 "supervision par programmes attendus, calibration et abstention."},
    "manual": {"label": "ManualDecisionModel", "conditioned": False,
               "description": "Suite d'identifiants d'actions fournie par l'utilisateur (construction manuelle)."},
    "neural": {"label": "NeuralDecisionModel", "conditioned": True,
               "description": "Politique apprise (MLP, GRU, LSTM, CfC, LTC, Transformer ; pointeur sur les actions) : "
                              "nécessite un modèle entraîné."},
}


def build_factory(name: str, weights: dict[str, float] | None = None, input_context: dict[str, Any] | None = None,
                  greedy: bool = False, neural_id: str | None = None,
                  choices: Sequence[str] = ()) -> Callable[[int], DecisionModel]:
    """Retourne `seed -> modèle`. Lève `ValueError` si le modèle demandé n'est pas utilisable."""
    weights = weights or {}
    if name == "random":
        return lambda seed: RandomDecisionModel(seed)
    if name == "weighted":
        return lambda seed: WeightedDecisionModel(weights, seed)
    if name == "heuristic":
        return lambda seed: HeuristicDecisionModel(input_context, seed=seed, greedy=greedy)
    if name == "manual":
        return lambda seed: ManualDecisionModel(choices)
    if name in READERS:
        from . import reader
        return reader.factory(input_context, greedy, profile=name)
    if name == "neural":
        from . import learned
        return learned.factory(neural_id, input_context, greedy)
    raise ValueError(f"modèle de décision inconnu : {name}")


def describe_models() -> list[dict[str, Any]]:
    """Modèles disponibles, avec leur disponibilité réelle (un modèle neuronal exige un entraînement préalable)."""
    from .learned import REGISTRY

    trained = REGISTRY.list()
    out = []
    for name in MODEL_NAMES:
        info = {"name": name, **MODEL_INFO[name], "available": True, "reason": None}
        if name == "neural":
            info["available"] = bool(trained)
            info["reason"] = None if trained else "aucun modèle entraîné (onglet Décision > Benchmark / entraînement)"
            info["trained"] = trained
        elif name in READERS:
            from .reader import available

            info["available"], info["reason"] = available(name)
        out.append(info)
    return out
