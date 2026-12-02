"""Registre d'extracteurs : ajout d'un extracteur sans modifier le pipeline."""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from .document import Document, ExtractionContext
from .models import SymbolCandidate


@runtime_checkable
class Extractor(Protocol):
    name: str
    produces: tuple[str, ...]
    description: str
    stage: str  # "value" (étape 11) ou "concept" (étape 13)

    def extract(self, document: Document, context: ExtractionContext) -> list[SymbolCandidate]:
        ...


class ExtractorRegistry:
    def __init__(self) -> None:
        self._items: dict[str, Extractor] = {}

    def register(self, extractor: Extractor) -> Extractor:
        self._items[extractor.name] = extractor
        return extractor

    def unregister(self, name: str) -> None:
        self._items.pop(name, None)

    def get(self, name: str) -> Extractor:
        return self._items[name]

    def names(self) -> list[str]:
        return list(self._items)

    def __contains__(self, name: str) -> bool:
        return name in self._items

    def stage(self, stage: str, enabled: dict[str, bool] | None = None) -> list[Extractor]:
        enabled = enabled or {}
        return [e for e in self._items.values() if e.stage == stage and enabled.get(e.name, True)]

    def describe(self) -> list[dict[str, Any]]:
        return [{"name": e.name, "produces": list(e.produces), "description": e.description, "stage": e.stage}
                for e in self._items.values()]


def default_extractor_registry() -> ExtractorRegistry:
    from .extractors import register_defaults

    registry = ExtractorRegistry()
    register_defaults(registry)
    return registry
