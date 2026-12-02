"""Modèle de décision appris générique (neuronal ou tabulaire) et registre des modèles entraînés."""
from __future__ import annotations

import json
import math
import random
import threading
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

import numpy as np

from ..transition import Action, State
from .encoders import get_encoder
from .features import Featurizer
from .models import DecisionModel, _require


class Scorer(Protocol):
    kind: str
    arch: str

    def scores(self, state: State, actions: Sequence[Action], feat: Featurizer) -> np.ndarray: ...
    def param_count(self) -> int: ...
    def size_bytes(self) -> int: ...


def softmax(scores: np.ndarray) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64)
    s = s - s.max()
    e = np.exp(s)
    return e / e.sum()


class NeuralDecisionModel(DecisionModel):
    """Modèle appris : softmax **uniquement** sur les actions autorisées par le moteur (`available_actions`)."""

    name = "neural"
    conditioned = True

    def __init__(self, scorer: Scorer, context: Mapping[str, Any], encoder: Any = None, seed: int | None = None,
                 greedy: bool = False, temperature: float = 1.0):
        if temperature <= 0 or not math.isfinite(temperature):
            raise ValueError("temperature > 0 requise")
        self.scorer = scorer
        self.feat = Featurizer(dict(context), encoder)
        self.greedy, self.temperature = greedy, temperature
        self._rng = random.Random(seed)
        self.decision_seconds: list[float] = []

    def probabilities(self, state: State, available_actions: Sequence[Action]) -> np.ndarray:
        actions = _require(available_actions)
        if len(actions) == 1:
            return np.ones(1)
        return softmax(self.scorer.scores(state, actions, self.feat) / self.temperature)

    def distribution(self, state: State, available_actions: Sequence[Action]) -> list[float] | None:
        return [float(x) for x in self.probabilities(state, available_actions)]

    def select(self, state: State, available_actions: Sequence[Action]) -> Action:
        actions = _require(available_actions)
        if len(actions) == 1:
            return actions[0]
        p = self.probabilities(state, actions)
        if self.greedy:
            return actions[int(np.argmax(p))]
        return self._rng.choices(actions, weights=p.tolist(), k=1)[0]


# -- registre -------------------------------------------------------------------------------------------------
class ModelRegistry:
    def __init__(self) -> None:
        self._models: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self.directory: Path | None = None

    def set_directory(self, path: Path | None) -> None:
        self.directory = path
        if path:
            path.mkdir(parents=True, exist_ok=True)

    def register(self, model_id: str, trained: Any, meta: dict[str, Any]) -> str:
        with self._lock:
            self._models[model_id] = {"trained": trained, "meta": meta}
        if self.directory is not None and getattr(trained, "kind", "") == "neural":
            try:
                trained.save(self.directory / f"{model_id}.pt")
                (self.directory / f"{model_id}.json").write_text(json.dumps(meta, ensure_ascii=False, default=str),
                                                                encoding="utf-8")
            except Exception:  # noqa: BLE001 - la persistance disque est facultative
                pass
        return model_id

    def load_directory(self) -> list[str]:
        """Recharge les politiques neuronales enregistrées (`<id>.pt` + `<id>.json`) ; ignore les fichiers illisibles."""
        if self.directory is None or not self.directory.is_dir():
            return []
        loaded = []
        for pt in sorted(self.directory.glob("*.pt")):
            if pt.stem in self._models:
                continue
            try:
                from .neural import TrainedPolicy

                trained = TrainedPolicy.load(pt)
                meta_path = pt.with_suffix(".json")
                meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
            except Exception:  # noqa: BLE001 - modèle d'une version incompatible, torch absent...
                continue
            with self._lock:
                self._models[pt.stem] = {"trained": trained, "meta": {**meta, "source": meta.get("source", "disque")}}
            loaded.append(pt.stem)
        return loaded

    def delete(self, model_id: str) -> bool:
        with self._lock:
            found = self._models.pop(model_id, None) is not None
        if self.directory is not None:
            for ext in (".pt", ".json"):
                (self.directory / f"{model_id}{ext}").unlink(missing_ok=True)
        return found

    def get(self, model_id: str | None) -> dict[str, Any]:
        with self._lock:
            if model_id is None and self._models:
                model_id = next(reversed(self._models))
            if model_id in self._models:
                return self._models[model_id]
        raise ValueError("aucun modèle neuronal entraîné" if model_id is None
                         else f"modèle inconnu : {model_id} (entraîner d'abord depuis le Decision Playground)")

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [{"id": k, **v["meta"]} for k, v in self._models.items()]

    def clear(self) -> None:
        with self._lock:
            self._models.clear()


REGISTRY = ModelRegistry()


def make_scorer(trained: Any) -> Scorer:
    if trained.kind == "neural":
        from .neural import PolicyScorer

        return PolicyScorer(trained)
    from .tabular import TabularScorer

    return TabularScorer(trained)


def factory(neural_id: str | None, input_context: Mapping[str, Any] | None, greedy: bool = False,
            encoder_options: dict[str, Any] | None = None) -> Callable[[int], DecisionModel]:
    """Fabrique `seed -> modèle` pour un modèle entraîné du registre (le dernier si `neural_id` est None)."""
    if input_context is None:
        raise ValueError("le modèle appris a besoin du contexte symbolique de la question (`question`)")
    entry = REGISTRY.get(neural_id)
    trained = entry["trained"]
    encoder, _ = get_encoder(trained.encoder, **(encoder_options or {}))
    scorer = make_scorer(trained)
    return lambda seed: NeuralDecisionModel(scorer, input_context, encoder, seed=seed, greedy=greedy)
