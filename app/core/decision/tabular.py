"""Références non neuronales : LightGBM (classement) et régression logistique (scikit-learn), optionnels.

Même entrée de chaque décision que les modèles neuronaux (étape courante, question, action), mais sans mémoire
d'historique au-delà de l'action précédente déjà incluse dans l'entrée d'étape.
"""
from __future__ import annotations

import importlib.util
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .dataset import Trace
from .features import D_DIM, S_DIM

HAS_LIGHTGBM = importlib.util.find_spec("lightgbm") is not None
HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None
TABULAR = ("lightgbm", "logreg")


def tabular_status() -> dict[str, dict[str, Any]]:
    return {"lightgbm": {"available": HAS_LIGHTGBM, "reason": None if HAS_LIGHTGBM else "paquet lightgbm absent"},
            "logreg": {"available": HAS_SKLEARN, "reason": None if HAS_SKLEARN else "paquet scikit-learn absent"}}


def _rows(t: Trace) -> tuple[np.ndarray, list[int]]:
    """Matrice (somme des candidats, S+D+Q+D) : [étape ; action précédente ; z ; action candidate]."""
    blocks, sizes = [], []
    for k, cand in enumerate(t.cands):
        shared = np.concatenate([t.X[k], t.z])
        blocks.append(np.hstack([np.broadcast_to(shared, (len(cand), shared.shape[0])), cand]))
        sizes.append(len(cand))
    return np.vstack(blocks), sizes


def build_matrix(traces: Sequence[Trace]) -> tuple[np.ndarray, np.ndarray, list[int]]:
    xs, ys, groups = [], [], []
    for t in traces:
        m, sizes = _rows(t)
        lab = np.zeros(len(m), dtype=np.int32)
        off = 0
        for k, n in enumerate(sizes):
            lab[off + int(t.y[k])] = 1
            off += n
        xs.append(m)
        ys.append(lab)
        groups.extend(sizes)
    return np.vstack(xs), np.concatenate(ys), groups


@dataclass
class TabularConfig:
    kind: str = "lightgbm"
    n_estimators: int = 120
    num_leaves: int = 15
    learning_rate: float = 0.1
    seed: int = 0


@dataclass
class TrainedTabular:
    cfg: TabularConfig
    model: Any
    encoder: str
    q_dim: int
    params: int
    size: int
    train_seconds: float
    history: list[dict[str, float]] = field(default_factory=list)
    best_epoch: int = 0
    kind: str = "tabular"


def train_tabular(train: Sequence[Trace], cfg: TabularConfig, encoder: str = "hashing") -> TrainedTabular:
    if cfg.kind not in TABULAR:
        raise ValueError(f"modèle tabulaire inconnu : {cfg.kind}")
    X, y, groups = build_matrix(train)
    t0 = time.perf_counter()
    if cfg.kind == "lightgbm":
        if not HAS_LIGHTGBM:
            raise RuntimeError("LightGBM n'est pas installé (dépendance optionnelle : pip install lightgbm)")
        import lightgbm as lgb

        model = lgb.LGBMRanker(objective="lambdarank", n_estimators=cfg.n_estimators, num_leaves=cfg.num_leaves,
                               learning_rate=cfg.learning_rate, min_child_samples=5, random_state=cfg.seed,
                               verbose=-1, n_jobs=1)
        model.fit(X, y, group=groups)
        params = sum(2 * tr["num_leaves"] - 1 for tr in model.booster_.dump_model()["tree_info"])  # nœuds d'arbres
        size = len(model.booster_.model_to_string().encode())
    else:
        if not HAS_SKLEARN:
            raise RuntimeError("scikit-learn n'est pas installé (dépendance optionnelle : pip install scikit-learn)")
        from sklearn.linear_model import LogisticRegression

        model = LogisticRegression(max_iter=500, class_weight="balanced", random_state=cfg.seed)
        model.fit(X, y)
        params = int(model.coef_.size + model.intercept_.size)
        size = params * 8
    return TrainedTabular(cfg, model, encoder, train[0].z.shape[0], params, size, round(time.perf_counter() - t0, 3))


class TabularScorer:
    def __init__(self, trained: TrainedTabular):
        self.trained, self.kind, self.arch = trained, "tabular", trained.cfg.kind

    def scores(self, state: Any, actions: Sequence[Any], feat: Any) -> np.ndarray:
        x, E = feat.current(state, actions)
        M = np.hstack([np.broadcast_to(np.concatenate([x, feat.z]), (len(E), len(x) + len(feat.z))), E])
        if self.trained.cfg.kind == "lightgbm":
            return np.asarray(self.trained.model.predict(M), dtype=np.float64)
        return np.asarray(self.trained.model.decision_function(M), dtype=np.float64)

    def param_count(self) -> int:
        return self.trained.params

    def size_bytes(self) -> int:
        return self.trained.size


def accuracy_tabular(trained: TrainedTabular, traces: Sequence[Trace]) -> dict[str, float]:
    """Exactitude teacher-forced (toutes étapes / étapes à choix réel)."""
    hit = steps = chit = csteps = 0
    for t in traces:
        m, sizes = _rows(t)
        pred = trained.model.predict(m) if trained.cfg.kind == "lightgbm" else trained.model.decision_function(m)
        off = 0
        for k, n in enumerate(sizes):
            ok = int(np.argmax(pred[off:off + n])) == int(t.y[k])
            hit += ok
            steps += 1
            if n > 1:
                chit += ok
                csteps += 1
            off += n
    return {"action_accuracy": hit / max(steps, 1), "choice_accuracy": chit / max(csteps, 1), "steps": steps,
            "choice_steps": csteps}
