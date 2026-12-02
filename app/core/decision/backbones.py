"""Configuration des lecteurs : aucune décision métier ne dépend du nom de l'encodeur."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ReaderSpec:
    model: str
    revision: str | None = None
    backend: str = "auto"


READERS = {
    "liquid": ReaderSpec("LiquidAI/LFM2.5-Encoder-230M",
                         "0b649ad0c684378b03d4d8304f7577a662ab89bc", "lfm2"),
    "camembert": ReaderSpec("almanach/camembert-base"),
}


def reader_spec(name: str, revision: str | None = None, backend: str | None = None) -> ReaderSpec:
    """Accepte un profil, un dépôt HF ou un chemin local ; pas de révision Liquid sur un autre modèle."""
    spec = READERS.get(name) or next((s for s in READERS.values() if s.model == name), ReaderSpec(name))
    selected = backend or spec.backend
    if selected not in ("auto", "lfm2"):
        raise ValueError(f"backend de lecteur inconnu : {selected}")
    return ReaderSpec(spec.model, revision if revision is not None else spec.revision, selected)
