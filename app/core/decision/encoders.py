"""Encodeurs de question interchangeables.

`hashing` (défaut) : léger, sans dépendance ni téléchargement. `liquid` : encodeur Hugging Face branchable (famille
LFM2.5-Encoder de Liquid AI, 230M/350M) chargé via `transformers` ; **aucun téléchargement n'est déclenché** sauf
si `allow_download=True`, et l'identifiant du modèle est un paramètre (non vérifié ici : à adapter à votre dépôt
local ou au nom exact publié). Si l'encodeur n'est pas utilisable, `get_encoder` retombe sur `hashing` et le dit.
"""
from __future__ import annotations

import importlib.util
from typing import Any

import numpy as np

from .features import HashingEncoder, QuestionEncoder, symbolic_summary

LIQUID_PRESETS = {"LFM2.5-Encoder-230M": {"parameters": 230_000_000}, "LFM2.5-Encoder-350M": {"parameters": 350_000_000}}
DEFAULT_LIQUID_MODEL = "LiquidAI/LFM2.5-Encoder-230M"


class TransformersEncoder:
    """Moyenne des états cachés d'un encodeur `transformers` + résumé symbolique."""

    name = "liquid"

    def __init__(self, model_name: str = DEFAULT_LIQUID_MODEL, allow_download: bool = False, device: str = "cpu",
                 max_length: int = 128):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        local = not allow_download
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local)
        self.model = AutoModel.from_pretrained(model_name, local_files_only=local).to(device).eval()
        self.device, self.max_length, self.model_name = device, max_length, model_name
        self.dim = int(self.model.config.hidden_size) + 16

    def encode(self, context: dict[str, Any]) -> np.ndarray:
        text = context.get("question") or context.get("working") or ""
        with self._torch.no_grad():
            batch = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=self.max_length).to(self.device)
            hidden = self.model(**batch).last_hidden_state[0]
            vec = hidden.mean(dim=0).cpu().numpy().astype(np.float32)
        return np.concatenate([vec, symbolic_summary(context)])


def encoder_status() -> dict[str, Any]:
    return {"hashing": {"available": True, "dim": HashingEncoder.dim},
            "liquid": {"available": importlib.util.find_spec("transformers") is not None
                       and importlib.util.find_spec("torch") is not None,
                       "requires": ["transformers", "torch", "modèle local ou allow_download=True"],
                       "default_model": DEFAULT_LIQUID_MODEL, "presets": LIQUID_PRESETS}}


def get_encoder(name: str = "hashing", **options: Any) -> tuple[QuestionEncoder, str | None]:
    """Retourne (encodeur, avertissement). Repli sur `hashing` avec avertissement si `liquid` est indisponible."""
    if name == "hashing":
        return HashingEncoder(), None
    if name == "liquid":
        try:
            return TransformersEncoder(**options), None
        except Exception as e:  # noqa: BLE001 - dépendance absente, modèle absent, hors ligne...
            return HashingEncoder(), (f"encodeur Liquid indisponible ({type(e).__name__}: {str(e)[:120]}) ; "
                                      "repli sur l'encodeur à hachage")
    raise ValueError(f"encodeur inconnu : {name}")
