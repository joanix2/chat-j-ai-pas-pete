"""Encodeurs de texte interchangeables pour la similarité sémantique (recherche de concepts métier).

| nom                     | dépendance                       | nature                                                    |
|-------------------------|----------------------------------|-----------------------------------------------------------|
| `none`                  | —                                | aucune similarité d'embedding (composante absente)         |
| `char_ngrams`           | numpy                            | n-grammes de caractères hachés : **référence non sémantique** |
| `sentence_transformers` | `sentence-transformers`          | modèle Sentence Transformers local (`model` = chemin ou id) |
| `liquid`                | `transformers`, `torch`          | encodeur Liquid AI (LFM2.5-Encoder), moyenne des états cachés |

Aucun téléchargement n'est déclenché sans `allow_download=True`. Un encodeur indisponible n'est jamais remplacé en
silence : `get_text_encoder` lève `EncoderUnavailable` avec la raison, et l'interface l'affiche.
"""
from __future__ import annotations

import importlib.util
import threading
import zlib
from typing import Any, Protocol, Sequence

import numpy as np

from ..nlp.normalization.text import fold

DEFAULT_LIQUID_MODEL = "LiquidAI/LFM2.5-Encoder-230M"
DEFAULT_ST_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class EncoderUnavailable(RuntimeError):
    pass


class TextEncoder(Protocol):
    name: str
    semantic: bool  # True si l'encodeur capture le sens (modèle appris), False pour une référence de surface

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Vecteurs L2-normalisés, une ligne par texte."""
        ...


def _normalize(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (m / n).astype(np.float32)


class CharNgramEncoder:
    """Sac de trigrammes de caractères (texte plié), haché sur `dim` composantes. Mesure une proximité de surface :
    utile comme référence, **pas** comme similarité sémantique."""

    name = "char_ngrams"
    semantic = False

    def __init__(self, dim: int = 1024, n: int = 3):
        self.dim, self.n = dim, n

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        m = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            s = f" {fold(t)} "
            for k in range(max(len(s) - self.n + 1, 1)):
                m[i, zlib.crc32(s[k:k + self.n].encode()) % self.dim] += 1.0
        return _normalize(m)


class SentenceTransformerEncoder:
    name = "sentence_transformers"
    semantic = True

    def __init__(self, model: str = DEFAULT_ST_MODEL, allow_download: bool = False, device: str = "cpu"):
        from sentence_transformers import SentenceTransformer

        self.model_name = model
        self.model = SentenceTransformer(model, local_files_only=not allow_download, device=device)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return _normalize(np.asarray(self.model.encode(list(texts), normalize_embeddings=True)))


class LiquidEncoder:
    """Encodeur `transformers` générique (famille LFM2.5-Encoder de Liquid AI par défaut) : moyenne des états cachés
    pondérée par le masque d'attention."""

    name = "liquid"
    semantic = True

    def __init__(self, model: str = DEFAULT_LIQUID_MODEL, allow_download: bool = False, device: str = "cpu",
                 max_length: int = 64):
        import torch

        from ..decision.reader import DEFAULT_REVISION, load_lfm2

        self._torch = torch
        self.model_name = model
        # le dépôt publie un MLM aux poids préfixés `lfm2.` : `AutoModel` chargerait des poids aléatoires
        self.tokenizer, self.model = load_lfm2(model, None if model != DEFAULT_LIQUID_MODEL else DEFAULT_REVISION,
                                               allow_download, device)
        self.device, self.max_length = device, max_length

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        with self._torch.no_grad():
            batch = self.tokenizer(list(texts), return_tensors="pt", padding=True, truncation=True,
                                   max_length=self.max_length).to(self.device)
            hidden = self.model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).float()
            vec = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        return _normalize(vec.cpu().numpy())


ENCODERS = ("none", "char_ngrams", "sentence_transformers", "liquid")


def encoder_status() -> list[dict[str, Any]]:
    has = lambda m: importlib.util.find_spec(m) is not None  # noqa: E731
    return [
        {"name": "none", "available": True, "semantic": False, "description": "Pas de similarité d'embedding."},
        {"name": "char_ngrams", "available": True, "semantic": False,
         "description": "Trigrammes de caractères hachés (référence de surface, non sémantique)."},
        {"name": "sentence_transformers", "available": has("sentence_transformers"), "semantic": True,
         "default_model": DEFAULT_ST_MODEL,
         "reason": None if has("sentence_transformers") else "paquet sentence-transformers absent",
         "description": "Modèle Sentence Transformers local (chemin ou identifiant en cache)."},
        {"name": "liquid", "available": has("transformers") and has("torch"), "semantic": True,
         "default_model": DEFAULT_LIQUID_MODEL,
         "reason": None if has("transformers") and has("torch") else "paquets transformers/torch absents",
         "description": "Encodeur Liquid AI LFM2.5 via transformers (moyenne des états cachés)."},
    ]


_cache: dict[tuple, TextEncoder] = {}
_lock = threading.Lock()


def get_text_encoder(name: str, model: str | None = None, allow_download: bool = False) -> TextEncoder | None:
    """Encodeur demandé (mis en cache) ; None pour `none` ; `EncoderUnavailable` s'il ne peut pas être chargé."""
    if name == "none":
        return None
    if name not in ENCODERS:
        raise ValueError(f"encodeur inconnu : {name} (choix : {', '.join(ENCODERS)})")
    key = (name, model, allow_download)
    with _lock:
        if key in _cache:
            return _cache[key]
        try:
            if name == "char_ngrams":
                enc: TextEncoder = CharNgramEncoder()
            elif name == "sentence_transformers":
                enc = SentenceTransformerEncoder(model or DEFAULT_ST_MODEL, allow_download)
            else:
                enc = LiquidEncoder(model or DEFAULT_LIQUID_MODEL, allow_download)
        except Exception as e:  # noqa: BLE001 - paquet absent, modèle absent, hors ligne...
            raise EncoderUnavailable(f"encodeur « {name} » indisponible : {type(e).__name__}: {str(e)[:200]}") from None
        _cache[key] = enc
        return enc
