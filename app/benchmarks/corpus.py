"""Lecture du corpus `neurosymbolic_benchmark/` (Text-to-DSL V0) et conversion vers les modèles de l'application.

Le corpus reste dans son dossier (configurable par `GP_BENCHMARK_DIR`, ignoré par git) : rien n'est recopié dans le
dépôt. Les champs « gold » (`ast`, `dsl`, `expected_*`, `reference_sql`, `semantic_links`...) ne sont lus que par
l'évaluateur, jamais transmis au pipeline : celui-ci ne reçoit que la question et le schéma.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

from ..schema.model import Attribute, Entity, Position, Relationship, Schema

SPLITS = ("train", "validation", "test")
_TYPES = {"INTEGER": "INTEGER", "DECIMAL": "FLOAT", "FLOAT": "FLOAT", "TEXT": "TEXT", "BOOLEAN": "BOOLEAN",
          "DATE": "DATE", "DATETIME": "DATETIME"}
_MONEY_UNITS = {"EUR", "USD", "€", "$"}


def convert_schema(raw: dict[str, Any]) -> Schema:
    """Schéma du corpus -> `Schema` : types, alias, unités (EUR -> sémantique MONEY), rôles et cardinalités des
    associations, disposition du diagramme."""
    layout = raw.get("layout", {})
    entities = []
    for e in raw["entities"]:
        attrs = []
        for a in e["attributes"]:
            unit = a.get("unit", "")
            attrs.append(Attribute(
                name=a["name"], type=_TYPES.get(a["type"], "TEXT"), nullable=a.get("nullable", True),
                primary_key=a.get("primary_key", False), aliases=a.get("aliases", []), unit=unit,
                semantic_type="MONEY" if unit.upper() in _MONEY_UNITS else "", description=a.get("description", "")))
        pos = layout.get(e["name"], {})
        entities.append(Entity(name=e["name"], display_name=e.get("display_name", ""), aliases=e.get("aliases", []),
                               attributes=attrs, description=e.get("description", ""),
                               position=Position(x=pos.get("x", 0), y=pos.get("y", 0))))
    rels = [Relationship(name=r.get("id", ""), source=r["source_entity"], source_attribute=r["source_attribute"],
                         target=r["target_entity"], target_attribute=r["target_attribute"], role=r.get("role", ""),
                         source_cardinality=r.get("source_cardinality", "0..N"),
                         target_cardinality=r.get("target_cardinality", "1"))
            for r in raw.get("relationships", [])]
    return Schema(name=raw.get("name") or raw["id"], description=f"Domaine « {raw['id']} » du benchmark neuro-symbolique",
                  entities=entities, relationships=rels)


@dataclass
class Corpus:
    root: Path

    @property
    def available(self) -> bool:
        return (self.root / "schemas.json").is_file()

    def require(self) -> "Corpus":
        if not self.available:
            raise FileNotFoundError(f"corpus du benchmark introuvable dans {self.root} (variable GP_BENCHMARK_DIR)")
        return self

    @cached_property
    def raw_schemas(self) -> dict[str, dict[str, Any]]:
        return {s["id"]: s for s in json.loads((self.root / "schemas.json").read_text(encoding="utf-8"))}

    def schema(self, schema_id: str) -> Schema:
        return convert_schema(self.raw_schemas[schema_id])

    def database(self, schema_id: str) -> Path:
        path = self.root / f"{schema_id}.sqlite"
        if not path.is_file():
            raise FileNotFoundError(f"base du domaine {schema_id} absente")
        return path

    def examples(self, split: str) -> list[dict[str, Any]]:
        path = self.root / f"{split}.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def semantic_probes(self) -> list[dict[str, Any]]:
        path = self.root / "semantic_links.jsonl"
        if not path.is_file():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def arithmetic_cases(self) -> dict[str, Any] | None:
        path = self.root / "arithmetic_smoke.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def summary(self) -> dict[str, Any]:
        if not self.available:
            return {"available": False, "root": str(self.root)}
        splits = {}
        for s in SPLITS:
            rows = self.examples(s)
            splits[s] = {"examples": len(rows), "schemas": sorted({r["schema_id"] for r in rows}),
                         "intents": sorted({r["group_id"].split(".", 1)[1] for r in rows})}
        readme = self.root / "README.md"
        return {"available": True, "root": str(self.root), "schemas": sorted(self.raw_schemas), "splits": splits,
                "semantic_probes": len(self.semantic_probes()),
                "readme": readme.read_text(encoding="utf-8") if readme.is_file() else ""}
