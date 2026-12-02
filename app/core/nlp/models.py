"""Modèles Pydantic du module NLP : candidats symboliques, jetons, corrections, configuration, trace.

Ce paquet est indépendant du moteur grammatical : il produit un *contexte symbolique* JSON que les
fournisseurs `@input.*` (core/providers/input.py) consomment sans importer spaCy.
"""
from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

CandidateStatus = Literal["certain", "hypothesis", "manual"]


class SymbolCandidate(BaseModel):
    """Fragment typé du texte, avec sa provenance. `start`/`end` : positions dans le texte original."""

    id: str
    type: str
    raw_text: str
    normalized_value: Any
    start: int
    end: int
    confidence: float | None = None  # uniquement si la bibliothèque fournit un score
    source: str  # composant ou bibliothèque d'origine (spacy, text2num, dateparser, rapidfuzz, ...)
    extractor: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    status: CandidateStatus = "certain"
    group: str | None = None  # groupe d'interprétations concurrentes (fragments qui se chevauchent)
    preferred: bool = True  # interprétation retenue par défaut dans son groupe


class Token(BaseModel):
    i: int
    text: str
    start: int
    end: int
    lemma: str | None = None
    pos: str | None = None
    tag: str | None = None
    morph: str | None = None
    dep: str | None = None
    head: int | None = None
    is_stop: bool = False
    protected: str | None = None  # nature du segment protégé


class Entity(BaseModel):
    text: str
    label: str
    start: int
    end: int
    source: str = "spacy"


class ProtectedSpan(BaseModel):
    start: int
    end: int
    kind: str
    text: str


class Correction(BaseModel):
    """Hypothèse de correction orthographique ; jamais appliquée de façon irréversible."""

    id: str
    start: int
    end: int
    original: str
    suggestion: str
    alternatives: list[str] = Field(default_factory=list)
    source: str  # schema | values | symspell
    method: str  # exact | rapidfuzz | symspell
    distance: int | None = None
    similarity: float | None = None
    status: Literal["proposed", "accepted", "rejected", "custom"] = "proposed"
    applied: bool = False


class SchemaLink(BaseModel):
    id: str
    kind: Literal["table", "attribute", "concept", "value", "relationship"]
    target: str  # `Table`, `Table.column`, nom de concept ou libellé de l'association
    start: int
    end: int
    raw_text: str
    method: str  # exact | lemma | alias | levenshtein | fuzzy | metadata
    similarity: float | None = None
    matched_term: str
    status: CandidateStatus = "certain"
    preferred: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)


class StepConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    params: dict[str, Any] = Field(default_factory=dict)


STEP_NAMES: tuple[str, ...] = (
    "language_detection", "unicode_normalization", "typographic_normalization", "tokenization",
    "protected_segments", "spelling_correction", "lemmatization", "morphosyntax", "dependencies",
    "named_entities", "value_extraction", "value_normalization", "concept_identification",
    "ambiguity_resolution", "symbolic_context",
)


class CandidateEdits(BaseModel):
    """Corrections manuelles de l'utilisateur appliquées après l'extraction."""

    model_config = ConfigDict(extra="forbid")

    removed: list[str] = Field(default_factory=list)
    modified: dict[str, dict[str, Any]] = Field(default_factory=dict)  # id -> champs remplacés
    added: list[SymbolCandidate] = Field(default_factory=list)


class NLPConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    language: str = "auto"  # auto | fr | en
    reference_date: date | None = None  # défaut : 2025-01-15, pour la reproductibilité
    timezone: str = "Europe/Paris"
    steps: dict[str, StepConfig] = Field(default_factory=dict)
    extractors: dict[str, bool] = Field(default_factory=dict)  # nom -> activé (défaut : tous)
    canonical_units: dict[str, str] = Field(default_factory=dict)
    corrections: dict[str, str] = Field(default_factory=dict)  # id -> accept | reject | <texte>
    edits: CandidateEdits = Field(default_factory=CandidateEdits)

    def step(self, name: str) -> StepConfig:
        return self.steps.get(name) or StepConfig()

    def enabled(self, name: str) -> bool:
        return self.step(name).enabled


DEFAULT_REFERENCE_DATE = date(2025, 1, 15)
DEFAULT_CANONICAL_UNITS: dict[str, str] = {
    "length": "meter", "mass": "kilogram", "volume": "liter", "temperature": "degree_Celsius",
    "area": "meter ** 2", "speed": "meter / second", "time": "second",
}


class StepTrace(BaseModel):
    name: str
    enabled: bool
    duration_ms: float = 0.0
    output: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None


class Analysis(BaseModel):
    """Résultat complet du pipeline ; sérialisable, sauvegardable et exportable en JSON."""

    original: str
    normalized: str
    working: str  # texte après corrections acceptées (utilisé par l'extraction)
    language: str
    language_detected: str | None = None
    reference_date: date
    timezone: str
    tokens: list[Token] = Field(default_factory=list)
    entities: list[Entity] = Field(default_factory=list)
    protected: list[ProtectedSpan] = Field(default_factory=list)
    corrections: list[Correction] = Field(default_factory=list)
    candidates: list[SymbolCandidate] = Field(default_factory=list)
    schema_links: list[SchemaLink] = Field(default_factory=list)
    unrecognized: list[dict[str, Any]] = Field(default_factory=list)
    context: dict[str, Any] = Field(default_factory=dict)
    trace: list[StepTrace] = Field(default_factory=list)
    config: NLPConfig = Field(default_factory=NLPConfig)
