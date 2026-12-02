"""Document en cours d'analyse et contexte partagé par les extracteurs."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from ...schema.model import Schema
from .models import (Correction, Entity, NLPConfig, ProtectedSpan, SchemaLink, SymbolCandidate, Token)
from .normalization.text import MappedText


@dataclass
class WTok:
    """Jeton en coordonnées du texte de travail (interne ; `Token` est exposé en coordonnées originales)."""

    i: int
    text: str
    start: int
    end: int
    lemma: str | None = None
    pos: str | None = None
    is_stop: bool = False
    is_punct: bool = False
    is_space: bool = False
    like_num: bool = False


@dataclass
class Document:
    """État mutable du pipeline. `working` est le texte analysé (corrections acceptées appliquées) ;
    toute position publique est convertie vers `original`."""

    original: str
    language: str = "fr"
    norm: MappedText | None = None
    working: MappedText | None = None
    tokens: list[Token] = field(default_factory=list)
    wtokens: list[WTok] = field(default_factory=list)  # jetons du texte de travail
    prelim_tokens: list[WTok] = field(default_factory=list)  # jetons du texte normalisé (avant corrections)
    entities: list[Entity] = field(default_factory=list)
    protected: list[ProtectedSpan] = field(default_factory=list)
    corrections: list[Correction] = field(default_factory=list)
    candidates: list[SymbolCandidate] = field(default_factory=list)
    schema_links: list[SchemaLink] = field(default_factory=list)
    cache: dict[str, Any] = field(default_factory=dict)
    spacy: Any = None  # doc spaCy (interne : ne sort jamais du paquet NLP)

    @property
    def text(self) -> str:
        """Texte sur lequel travaillent les extracteurs."""
        assert self.working is not None
        return self.working.text

    def original_span(self, start: int, end: int) -> tuple[int, int]:
        assert self.working is not None
        return self.working.to_original(start, end)

    def candidate(self, *, type: str, start: int, end: int, normalized_value: Any, source: str, extractor: str,
                  confidence: float | None = None, metadata: dict[str, Any] | None = None, status: str = "certain",
                  suffix: str = "") -> SymbolCandidate:
        """Candidat positionné sur le texte original à partir d'un intervalle du texte de travail."""
        a, b = self.original_span(start, end)
        return SymbolCandidate(
            id=f"{type}:{a}-{b}:{extractor}{suffix}", type=type, raw_text=self.original[a:b],
            normalized_value=normalized_value, start=a, end=b, confidence=confidence, source=source,
            extractor=extractor, metadata={"working_text": self.text[start:end], **(metadata or {})}, status=status)  # type: ignore[arg-type]


@dataclass
class ExtractionContext:
    config: NLPConfig
    language: str
    reference: datetime
    timezone: str
    schema: Schema | None = None
    linker: Any = None  # SchemaLinker
    values: dict[str, list[Any]] = field(default_factory=dict)  # "Table.col" -> valeurs connues
    canonical_units: dict[str, str] = field(default_factory=dict)

    def extractor_params(self, name: str) -> dict[str, Any]:
        return self.config.step("value_extraction").params.get(name, {})
