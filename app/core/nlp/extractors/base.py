"""Socle commun des extracteurs."""
from __future__ import annotations

from typing import Any

from ..document import Document, ExtractionContext
from ..models import SymbolCandidate
from ..normalization.dates import find_temporal
from ..normalization.numbers import NumberSpan, find_numbers


class BaseExtractor:
    name = "base"
    produces: tuple[str, ...] = ()
    description = ""
    stage = "value"

    def extract(self, document: Document, context: ExtractionContext) -> list[SymbolCandidate]:  # pragma: no cover
        raise NotImplementedError


def numbers_of(document: Document, context: ExtractionContext) -> list[NumberSpan]:
    if "numbers" not in document.cache:
        document.cache["numbers"] = find_numbers(document.text, context.language)
    return document.cache["numbers"]


def temporals_of(document: Document, context: ExtractionContext) -> list[Any]:
    if "temporals" not in document.cache:
        document.cache["temporals"] = find_temporal(document.text, context.language, context.reference,
                                                    context.timezone)
    return document.cache["temporals"]
