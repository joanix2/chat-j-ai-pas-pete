"""Modèles de décision neuronaux (PyTorch, optionnel) : encodeur d'historique + pointeur sur les actions autorisées.

    h_t        = RNN(h_{t-1}, u_t),   u_t = MLP([état_t ; action_{t-1}]) + W z_q
    score(a_i) = f_theta(h_t, z_q, e_{a_i}),   p(a_i) = softmax_i(score(a_i))  sur les seules actions du masque

Le masque est celui du moteur : un modèle ne peut ni créer ni débloquer une action. Architectures interchangeables
du « noyau » `h_t` : `mlp` (sans mémoire), `gru`, `lstm`, `cfc` / `ltc` (réseaux liquides, paquet `ncps`, optionnel)
et `transformer` (petit, causal). Tous partagent les mêmes caractéristiques (`features.py`) et les mêmes traces.
"""
from __future__ import annotations

import importlib.util
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .dataset import Trace
from .features import D_DIM, S_DIM

ARCHS = ("mlp", "gru", "lstm", "cfc", "ltc", "transformer")
X_DIM = S_DIM + D_DIM

try:  # PyTorch est une dépendance optionnelle
    import torch
    from torch import nn
    from torch.nn import functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover - dépend de l'environnement
    HAS_TORCH = False

HAS_NCPS = importlib.util.find_spec("ncps") is not None


def arch_status() -> dict[str, dict[str, Any]]:
    out = {}
    for a in ARCHS:
        ok = HAS_TORCH and (HAS_NCPS or a not in ("cfc", "ltc"))
        out[a] = {"available": ok, "reason": None if ok else ("PyTorch absent" if not HAS_TORCH else "paquet ncps absent")}
    return out


def require_torch() -> None:
    if not HAS_TORCH:
        raise RuntimeError("PyTorch n'est pas installé (dépendance optionnelle : pip install torch)")


@dataclass
class TrainConfig:
    arch: str = "gru"
    hidden: int = 64
    layers: int = 1
    epochs: int = 40
    lr: float = 3e-3
    batch_size: int = 16
    weight_decay: float = 1e-4
    dropout: float = 0.0
    heads: int = 4
    patience: int = 8
    seed: int = 0
    max_candidates: int = 64  # plafond d'entraînement uniquement (l'inférence n'écarte jamais d'action)

    def validate(self) -> None:
        if self.arch not in ARCHS:
            raise ValueError(f"architecture inconnue : {self.arch} (choix : {', '.join(ARCHS)})")
        if self.hidden < 4 or self.layers < 1 or self.epochs < 1 or self.batch_size < 1 or self.lr <= 0:
            raise ValueError("hyperparamètres invalides")
        if self.arch == "transformer" and self.hidden % self.heads:
            raise ValueError("transformer : hidden doit être un multiple de heads")


if HAS_TORCH:

    class PointerPolicy(nn.Module):
        def __init__(self, cfg: TrainConfig, q_dim: int):
            super().__init__()
            cfg.validate()
            if cfg.arch in ("cfc", "ltc") and not HAS_NCPS:
                raise RuntimeError("l'architecture liquide demande le paquet optionnel `ncps` (pip install ncps)")
            h = cfg.hidden
            self.arch, self.hidden = cfg.arch, h
            self.inp = nn.Sequential(nn.Linear(X_DIM, h), nn.GELU())
            self.q = nn.Sequential(nn.Linear(q_dim, h), nn.GELU())
            if cfg.arch == "mlp":
                self.core = nn.Sequential(*[m for _ in range(cfg.layers) for m in (nn.Linear(h, h), nn.GELU())])
            elif cfg.arch in ("gru", "lstm"):
                cls = nn.GRU if cfg.arch == "gru" else nn.LSTM
                self.core = cls(h, h, cfg.layers, batch_first=True, dropout=cfg.dropout if cfg.layers > 1 else 0.0)
            elif cfg.arch in ("cfc", "ltc"):
                from ncps.torch import CfC, LTC

                cls = CfC if cfg.arch == "cfc" else LTC
                self.core = nn.ModuleList([cls(h, h, batch_first=True) for _ in range(cfg.layers)])
            else:  # transformer
                self.pos = nn.Embedding(128, h)
                layer = nn.TransformerEncoderLayer(h, cfg.heads, 2 * h, cfg.dropout, batch_first=True, norm_first=True)
                self.core = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)
            self.cand = nn.Sequential(nn.Linear(D_DIM, h), nn.GELU())
            self.score = nn.Sequential(nn.Linear(4 * h, h), nn.GELU(), nn.Linear(h, 1))

        def sequence(self, X: "torch.Tensor", Z: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
            qz = self.q(Z)
            u = self.inp(X) + qz.unsqueeze(1)
            if self.arch == "mlp":
                h = self.core(u)
            elif self.arch in ("gru", "lstm"):
                h, _ = self.core(u)
            elif self.arch in ("cfc", "ltc"):
                h = u
                for layer in self.core:
                    h, _ = layer(h)
            else:
                t = u.shape[1]
                u = u + self.pos(torch.arange(t, device=u.device)).unsqueeze(0)
                causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=u.device), diagonal=1)
                h = self.core(u, mask=causal)
            return h, qz

        def forward(self, X: "torch.Tensor", Z: "torch.Tensor", C: "torch.Tensor", M: "torch.Tensor") -> "torch.Tensor":
            h, qz = self.sequence(X, Z)
            e = self.cand(C)  # (B, T, N, H)
            hh = h.unsqueeze(2).expand_as(e)
            qq = qz.unsqueeze(1).unsqueeze(2).expand_as(e)
            s = self.score(torch.cat([hh, qq, e, hh * e], dim=-1)).squeeze(-1)
            return s.masked_fill(~M, float("-inf"))


def count_params(model: Any) -> int:
    return sum(p.numel() for p in model.parameters())


# -- empaquetage -------------------------------------------------------------------------------------------
def pack(traces: Sequence[Trace], cap: int = 64, seed: int = 0) -> dict[str, "torch.Tensor"]:
    """Tenseurs rembourrés : X (B,T,x), Z (B,Q), C (B,T,N,D), M (B,T,N), Y (B,T) ; Y=-100 hors étapes réelles."""
    require_torch()
    rng = random.Random(seed)
    B = len(traces)
    T = max(t.steps for t in traces)
    N = min(cap, max(len(c) for t in traces for c in t.cands))
    X = np.zeros((B, T, X_DIM), np.float32)
    Z = np.zeros((B, traces[0].z.shape[0]), np.float32)
    C = np.zeros((B, T, N, D_DIM), np.float32)
    M = np.zeros((B, T, N), bool)
    Y = np.full((B, T), -100, np.int64)
    for b, t in enumerate(traces):
        Z[b] = t.z
        X[b, : t.steps] = t.X
        for k, cand in enumerate(t.cands):
            idx = list(range(len(cand)))
            y = int(t.y[k])
            if len(idx) > N:
                others = rng.sample([i for i in idx if i != y], N - 1)
                idx = sorted(others + [y])
            C[b, k, : len(idx)] = cand[idx]
            M[b, k, : len(idx)] = True
            Y[b, k] = idx.index(y)
        M[b, t.steps:, 0] = True  # étapes de remplissage : un seul « candidat » pour éviter les NaN
    return {"X": torch.from_numpy(X), "Z": torch.from_numpy(Z), "C": torch.from_numpy(C),
            "M": torch.from_numpy(M), "Y": torch.from_numpy(Y)}


@torch.no_grad() if HAS_TORCH else (lambda f: f)
def accuracy(model: Any, data: dict[str, Any]) -> dict[str, float]:
    """Exactitude teacher-forced : toutes étapes et étapes à choix réel (au moins deux actions)."""
    model.eval()
    logits = model(data["X"], data["Z"], data["C"], data["M"])
    pred = logits.argmax(-1)
    real = data["Y"] != -100
    hit = (pred == data["Y"]) & real
    multi = real & (data["M"].sum(-1) > 1)
    return {"action_accuracy": float(hit.sum() / max(real.sum(), 1)),
            "choice_accuracy": float((hit & multi).sum() / max(multi.sum(), 1)), "steps": int(real.sum()),
            "choice_steps": int(multi.sum())}


@dataclass
class TrainedPolicy:
    cfg: TrainConfig
    q_dim: int
    encoder: str
    model: Any
    params: int
    train_seconds: float
    history: list[dict[str, float]] = field(default_factory=list)
    best_epoch: int = 0
    kind: str = "neural"

    def save(self, path: Path) -> None:
        torch.save({"cfg": asdict(self.cfg), "q_dim": self.q_dim, "encoder": self.encoder,
                    "state": self.model.state_dict(), "train_seconds": self.train_seconds,
                    "history": self.history, "best_epoch": self.best_epoch}, path)

    @classmethod
    def load(cls, path: Path) -> "TrainedPolicy":
        require_torch()
        blob = torch.load(path, map_location="cpu", weights_only=True)
        cfg = TrainConfig(**blob["cfg"])
        model = PointerPolicy(cfg, blob["q_dim"])
        model.load_state_dict(blob["state"])
        model.eval()
        return cls(cfg, blob["q_dim"], blob["encoder"], model, count_params(model), blob["train_seconds"],
                   blob["history"], blob["best_epoch"])


def train_policy(train: Sequence[Trace], val: Sequence[Trace] | None, cfg: TrainConfig, encoder: str = "hashing",
                 progress: Any = None) -> TrainedPolicy:
    """Entraîne une politique par entropie croisée (teacher forcing) ; garde le meilleur point de validation."""
    require_torch()
    cfg.validate()
    if not train:
        raise ValueError("jeu d'entraînement vide")
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    model = PointerPolicy(cfg, train[0].z.shape[0])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    val_data = pack(val, cfg.max_candidates, cfg.seed) if val else None
    order = list(range(len(train)))
    rng = random.Random(cfg.seed)
    best, best_state, best_epoch, bad = -1.0, None, 0, 0
    history: list[dict[str, float]] = []
    t0 = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        rng.shuffle(order)
        total, n = 0.0, 0
        for i in range(0, len(order), cfg.batch_size):
            batch = pack([train[j] for j in order[i:i + cfg.batch_size]], cfg.max_candidates, cfg.seed + epoch)
            logits = model(batch["X"], batch["Z"], batch["C"], batch["M"])
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch["Y"].reshape(-1), ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(batch["X"])
            n += len(batch["X"])
        row = {"epoch": epoch, "loss": round(total / max(n, 1), 5)}
        score = -row["loss"]
        if val_data is not None:
            acc = accuracy(model, val_data)
            row.update({"val_action_accuracy": round(acc["action_accuracy"], 4),
                        "val_choice_accuracy": round(acc["choice_accuracy"], 4)})
            score = acc["choice_accuracy"] + acc["action_accuracy"] * 1e-3 - row["loss"] * 1e-6
        history.append(row)
        if progress:
            progress(epoch, cfg.epochs, row)
        if score > best:
            best, best_epoch, bad = score, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return TrainedPolicy(cfg, train[0].z.shape[0], encoder, model, count_params(model),
                         round(time.perf_counter() - t0, 3), history, best_epoch)


class PolicyScorer:
    """Évalue les actions autorisées avec une politique entraînée (`Scorer`)."""

    def __init__(self, trained: TrainedPolicy):
        require_torch()
        self.trained, self.kind, self.arch = trained, trained.kind, trained.cfg.arch

    @torch.no_grad()
    def scores(self, state: Any, actions: Sequence[Any], feat: Any) -> np.ndarray:
        hist = feat.history(state)
        x, E = feat.current(state, actions)
        X = torch.from_numpy(np.concatenate([hist, x[None]], axis=0))[None]
        Z = torch.from_numpy(feat.z)[None]
        C = torch.from_numpy(E)[None, None].expand(1, X.shape[1], -1, -1)
        M = torch.ones(1, X.shape[1], E.shape[0], dtype=torch.bool)
        logits = self.trained.model(X, Z, C, M)[0, -1]
        return logits.numpy()

    def param_count(self) -> int:
        return self.trained.params

    def size_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.trained.model.parameters())
