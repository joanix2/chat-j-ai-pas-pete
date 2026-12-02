"""Estimateur de taille : (architecture, dimension cachée, couches) -> paramètres et poids FP32 / FP16 / INT8."""
from __future__ import annotations

from typing import Any

from .encoders import LIQUID_PRESETS
from .features import D_DIM, Q_DIM
from .neural import ARCHS, HAS_NCPS, HAS_TORCH, X_DIM, TrainConfig

BYTES = {"fp32": 4, "fp16": 2, "int8": 1}


def _formula(arch: str, h: int, layers: int, q_dim: int) -> int | None:
    """Nombre exact de paramètres de `PointerPolicy` (vérifié contre PyTorch dans les tests)."""
    base = (X_DIM * h + h) + (q_dim * h + h) + (D_DIM * h + h) + (4 * h * h + h) + (h + 1)
    if arch == "mlp":
        core = layers * (h * h + h)
    elif arch == "gru":
        core = layers * (6 * h * h + 6 * h)
    elif arch == "lstm":
        core = layers * (8 * h * h + 8 * h)
    elif arch == "transformer":
        core = 128 * h + layers * (8 * h * h + 11 * h)
    else:
        return None  # cfc / ltc : dépend des paramètres internes de ncps, mesuré par instanciation
    return base + core


def sizes(params: int) -> dict[str, dict[str, float]]:
    return {k: {"bytes": params * b, "mb": round(params * b / 2**20, 4)} for k, b in BYTES.items()}


def estimate(arch: str, hidden: int, layers: int = 1, q_dim: int = Q_DIM, encoder: str | None = None) -> dict[str, Any]:
    if arch not in ARCHS:
        raise ValueError(f"architecture inconnue : {arch}")
    if hidden < 1 or layers < 1:
        raise ValueError("hidden et layers doivent être >= 1")
    params, method = _formula(arch, hidden, layers, q_dim), "formule"
    if params is None or (HAS_TORCH and arch in ("cfc", "ltc") and HAS_NCPS):
        if HAS_TORCH and (HAS_NCPS or arch not in ("cfc", "ltc")):
            from .neural import PointerPolicy, count_params

            params, method = count_params(PointerPolicy(TrainConfig(arch=arch, hidden=hidden, layers=layers,
                                                                    heads=_heads(hidden)), q_dim)), "instanciation"
    out: dict[str, Any] = {"arch": arch, "hidden": hidden, "layers": layers, "q_dim": q_dim, "method": method,
                           "decision_head": {"params": params, "sizes": sizes(params)} if params else None}
    if params is None:
        out["note"] = "paramètres inconnus sans PyTorch/ncps pour cette architecture"
    if encoder:
        enc = LIQUID_PRESETS.get(encoder)
        if enc is None:
            raise ValueError(f"encodeur inconnu : {encoder} ({', '.join(LIQUID_PRESETS)})")
        out["encoder"] = {"name": encoder, "params": enc["parameters"], "sizes": sizes(enc["parameters"])}
        if params:
            total = params + enc["parameters"]
            out["total"] = {"params": total, "sizes": sizes(total)}
    return out


def _heads(hidden: int) -> int:
    for h in (4, 2, 1):
        if hidden % h == 0:
            return h
    return 1


def table(hidden_dims: list[int], layers_list: list[int], archs: list[str] | None = None) -> list[dict[str, Any]]:
    rows = []
    for a in archs or list(ARCHS):
        for h in hidden_dims:
            for n in layers_list:
                try:
                    e = estimate(a, h, n)
                except (RuntimeError, ValueError):
                    continue
                rows.append({"arch": a, "hidden": h, "layers": n, "params": (e["decision_head"] or {}).get("params"),
                             "sizes": (e["decision_head"] or {}).get("sizes")})
    return rows
