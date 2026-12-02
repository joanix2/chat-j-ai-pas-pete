"""Extracteurs de concepts du schéma : tables, attributs, concepts métier (à partir de la liaison au schéma)."""
from __future__ import annotations

from ..document import Document, ExtractionContext
from ..models import SymbolCandidate
from .base import BaseExtractor


def _from_links(document: Document, context: ExtractionContext, kind: str, type_: str, name: str):
    out = []
    schema = context.schema
    for l in document.schema_links:
        if l.kind != kind:
            continue
        if kind == "table":
            value = {"table": l.target}
        elif kind == "relationship":
            md = l.metadata
            value = {"relationship": l.target, "source": md.get("source_table"), "target": md.get("target_table"),
                     "source_attribute": md.get("source_attribute"), "target_attribute": md.get("target_attribute"),
                     "role": md.get("role")}
        elif kind == "attribute":
            table, column = l.target.split(".")
            md = l.metadata
            value = {"table": table, "column": column, "qualified": l.target, "type": md.get("type"),
                     "semantic_type": md.get("semantic_type") or None, "unit": md.get("unit") or None}
        else:
            c = next((c for c in (schema.concepts if schema else []) if c.name == l.target), None)
            value = {"concept": l.target, "definition": c.definition if c else None, "kind": c.kind if c else None,
                     "tables": c.tables if c else []}
        source = "schema" if l.method in ("exact", "alias", "lemma") else "rapidfuzz"
        a, b = l.start, l.end
        out.append(document.candidate(
            type=type_, start=a, end=b, normalized_value=value, source=source, extractor=name,
            confidence=l.similarity, status=l.status, suffix=f"@{l.target}",
            metadata={"link": l.id, "method": l.method, "matched_term": l.matched_term,
                      "origin": l.metadata.get("origin")}))
    return out


class SchemaEntityExtractor(BaseExtractor):
    name = "SchemaEntityExtractor"
    produces = ("TABLE",)
    description = "Tables (entités) du schéma reconnues par nom, nom d'affichage, alias, lemme ou distance d'édition."
    stage = "concept"

    def extract(self, document: Document, context: ExtractionContext) -> list[SymbolCandidate]:
        return _from_links(document, context, "table", "TABLE", self.name)


class SchemaAttributeExtractor(BaseExtractor):
    name = "SchemaAttributeExtractor"
    produces = ("ATTRIBUTE",)
    description = "Attributs du schéma reconnus (nom, alias, lemme, distance d'édition RapidFuzz)."
    stage = "concept"

    def extract(self, document: Document, context: ExtractionContext) -> list[SymbolCandidate]:
        return _from_links(document, context, "attribute", "ATTRIBUTE", self.name)


class SchemaRelationshipExtractor(BaseExtractor):
    name = "SchemaRelationshipExtractor"
    produces = ("RELATIONSHIP",)
    description = ("Rôles d'association du schéma (« acheteur », « commercial ») : distinguent deux clés étrangères "
                   "vers la même entité.")
    stage = "concept"

    def extract(self, document: Document, context: ExtractionContext) -> list[SymbolCandidate]:
        return _from_links(document, context, "relationship", "RELATIONSHIP", self.name)


class SchemaConceptExtractor(BaseExtractor):
    name = "SchemaConceptExtractor"
    produces = ("CONCEPT",)
    description = "Concepts métier du schéma (expressions et agrégations nommées, ex. chiffre d'affaires)."
    stage = "concept"

    def extract(self, document: Document, context: ExtractionContext) -> list[SymbolCandidate]:
        return _from_links(document, context, "concept", "CONCEPT", self.name)
