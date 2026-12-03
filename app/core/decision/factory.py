"""Construction des modèles de décision par nom : un seul point d'entrée pour l'API, le chat et les benchmarks."""
from __future__ import annotations

from typing import Any, Callable, Sequence

from .heuristic import HeuristicDecisionModel
from .models import DecisionModel, ManualDecisionModel, RandomDecisionModel, WeightedDecisionModel
from .backbones import READERS

SCORERS = ("embedding", "llm", "energy", "hybrid")
MODEL_NAMES = ("random", "weighted", "heuristic", *READERS, "liquidnet", "manual", "neural", *SCORERS)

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
    "liquidnet": {"label": "LiquidNetDecisionModel", "conditioned": True,
                  "description": "Réseau liquide (CfC) dont la dynamique est réglée par le schéma UML (encodeur de "
                                 "graphe + FiLM) ; reçoit la question (mots statiques + liens symboliques) et choisit "
                                 "parmi les actions autorisées. Calibré, avec abstention."},
    "manual": {"label": "ManualDecisionModel", "conditioned": False,
               "description": "Suite d'identifiants d'actions fournie par l'utilisateur (construction manuelle)."},
    "embedding": {"label": "EmbeddingScorer", "conditioned": True,
                  "description": "Similarité cosinus question / description de chaque transition (encodeur préentraîné "
                                 "gelé, sans entraînement). Les choix de structure suivent les poids de la grammaire."},
    "llm": {"label": "LLMScorer", "conditioned": True,
            "description": "Petit LLM local quantifié (GGUF, llama.cpp) : logits du jeton suivant masqués sur les "
                           "étiquettes des transitions autorisées. Aucun fine-tuning."},
    "energy": {"label": "EnergyScorer", "conditioned": True,
               "description": "Inspiré de JEPA : chaque transition est jugée sur l'énergie de l'état futur simulé "
                              "(éléments de la question inutilisés + distance d'embedding question / programme)."},
    "hybrid": {"label": "HybridScorer", "conditioned": True,
               "description": "Produit d'experts : somme pondérée des log-probabilités de plusieurs moteurs."},
    "neural": {"label": "NeuralDecisionModel", "conditioned": True,
               "description": "Politique apprise (MLP, GRU, LSTM, CfC, LTC, Transformer ; pointeur sur les actions) : "
                              "nécessite un modèle entraîné."},
}


def build_factory(name: str, weights: dict[str, float] | None = None, input_context: dict[str, Any] | None = None,
                  greedy: bool = False, neural_id: str | None = None,
                  choices: Sequence[str] = (), params: dict[str, Any] | None = None) -> Callable[[int], DecisionModel]:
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
    if name in READERS or name == "liquidnet":
        if name == "liquidnet":
            from . import liquidnet
            build = liquidnet.factory(input_context, greedy, checkpoint=(params or {}).get("checkpoint"))
        else:
            from . import reader
            build = reader.factory(input_context, greedy, profile=name, checkpoint=(params or {}).get("checkpoint"))
        w_rules = float((params or {}).get("rules_weight", 0) or 0)
        if w_rules > 0:  # combinaison règles + lecteur (produit pondéré des distributions)
            from .models import ProductDecisionModel
            w_reader = float((params or {}).get("reader_weight", 1.0))
            return lambda seed: ProductDecisionModel(
                [(HeuristicDecisionModel(input_context, seed=seed, greedy=True), w_rules), (build(seed), w_reader)],
                greedy=greedy, seed=seed)
        return build
    if name == "neural":
        from . import learned
        return learned.factory(neural_id, input_context, greedy)
    if name in SCORERS:
        from .scoring import ScorerDecisionModel
        scorer = get_scorer(name, params or {})
        temperature = float((params or {}).get("temperature", 1.0))
        return lambda seed: ScorerDecisionModel(scorer, input_context, seed, greedy, temperature)
    raise ValueError(f"modèle de décision inconnu : {name}")


_SCORERS: dict[str, Any] = {}


def get_scorer(name: str, params: dict[str, Any]) -> Any:
    """Moteur à scores (instance partagée par paramètres : le LLM et l'encodeur ne sont chargés qu'une fois).

    Paramètres : `encoder` (embedding/energy), `model` (llm : fichier GGUF dans data/models/gguf ou chemin),
    `rollout` (energy : moteur de déroulé, défaut heuristic), `parts` (hybrid : {moteur: poids}), `n_threads`."""
    import json

    from . import scoring as S
    key = name + json.dumps(params, sort_keys=True, default=str)
    if key in _SCORERS:
        return _SCORERS[key]
    if name == "embedding":
        sc = S.EmbeddingScorer(params.get("encoder", "sentence_transformers"))
    elif name == "llm":
        from pathlib import Path

        from ...config import settings
        model = params.get("model", "qwen2.5-0.5b-instruct-q4_k_m.gguf")
        path = Path(model) if Path(model).is_absolute() else settings.models_dir / "gguf" / model
        if not path.is_file():
            raise ValueError(f"modèle GGUF absent : {path}")
        sc = S.LLMScorer(str(path), n_threads=int(params.get("n_threads", 8)), debias=bool(params.get("debias", True)))
    elif name == "energy":
        rollout = params.get("rollout", "heuristic")
        sc = S.EnergyScorer(S.HeuristicScorer() if rollout == "heuristic" else get_scorer(rollout, {}),
                            params.get("encoder", "sentence_transformers"), float(params.get("a", 1.0)),
                            float(params.get("b", 2.0)))
    elif name == "hybrid":
        parts = params.get("parts") or {"heuristic": 1.0, "embedding": 0.5}
        built = []
        for part, w in parts.items():
            sub = params.get(part, {}) if isinstance(params.get(part), dict) else {}
            built.append((S.HeuristicScorer() if part == "heuristic" else get_scorer(part, sub), float(w)))
        sc = S.HybridScorer(built)
    else:
        raise ValueError(f"moteur à scores inconnu : {name}")
    _SCORERS[key] = sc
    return sc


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
        elif name == "liquidnet":
            from ...config import settings

            ok = (settings.models_dir / "liquidnet_spider.pt").is_file()
            info["available"], info["reason"] = ok, None if ok else "aucun modèle liquidnet entraîné"
        out.append(info)
    return out
