"""Métamodèle de schéma (UML simplifié) : entités, attributs, relations.

Indépendant de SQLAlchemy et de SQLite : `relational.py` en dérive les métadonnées SQLAlchemy.
Une relation est une association UML « many-to-one » (ou « one-to-one ») matérialisée par une clé
étrangère : `source.source_attribute` référence `target.target_attribute`. Les associations
many-to-many se modélisent par une entité d'association.
"""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

DataTypeName = Literal["INTEGER", "FLOAT", "TEXT", "BOOLEAN", "DATE", "DATETIME"]
DATA_TYPES: tuple[str, ...] = ("INTEGER", "FLOAT", "TEXT", "BOOLEAN", "DATE", "DATETIME")
NUMERIC_TYPES = frozenset({"INTEGER", "FLOAT"})

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class Attribute(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    type: DataTypeName = "TEXT"
    nullable: bool = True
    primary_key: bool = False
    unique: bool = False
    default: str | int | float | bool | None = None
    description: str = ""
    # métadonnées sémantiques (liaison langage naturel -> schéma) ; sans effet sur la base
    display_name: str = ""
    aliases: list[str] = Field(default_factory=list)
    semantic_type: str = ""  # MONEY, QUANTITY, CITY, PERSON, DATE, ...
    unit: str = ""
    examples: list[str | int | float | bool] = Field(default_factory=list)


class Position(BaseModel):
    x: float = 0
    y: float = 0


class Entity(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    attributes: list[Attribute] = Field(default_factory=list)
    description: str = ""
    position: Position = Field(default_factory=Position)
    display_name: str = ""
    aliases: list[str] = Field(default_factory=list)

    def attribute(self, name: str) -> Attribute | None:
        return next((a for a in self.attributes if a.name == name), None)

    @property
    def primary_key(self) -> list[Attribute]:
        return [a for a in self.attributes if a.primary_key]


class Relationship(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = ""
    source: str  # entité qui porte la clé étrangère
    source_attribute: str
    target: str  # entité référencée
    target_attribute: str
    kind: Literal["many_to_one", "one_to_one"] = "many_to_one"
    on_delete: Literal["NO ACTION", "CASCADE", "SET NULL", "RESTRICT"] = "NO ACTION"
    description: str = ""
    # rôle UML de la cible vue depuis la source (« acheteur », « commercial ») et ses synonymes : distingue deux
    # associations vers la même entité ; sans effet sur la base
    role: str = ""
    aliases: list[str] = Field(default_factory=list)
    source_cardinality: str = "0..N"
    target_cardinality: str = "1"

    @property
    def label(self) -> str:
        return self.name or f"{self.source}.{self.source_attribute}->{self.target}.{self.target_attribute}"


class Concept(BaseModel):
    """Concept métier qui n'est pas une simple colonne (expression ou agrégation)."""

    model_config = ConfigDict(extra="forbid")

    name: str
    display_name: str = ""
    aliases: list[str] = Field(default_factory=list)
    description: str = ""
    kind: Literal["expression", "aggregation", "filter"] = "expression"
    definition: str = ""  # ex. SUM(OrderItems.quantity * Products.price)
    tables: list[str] = Field(default_factory=list)


class SchemaDiagnostic(BaseModel):
    severity: Literal["error", "warning"]
    code: str
    message: str
    entity: str | None = None


class Schema(BaseModel):
    """Schéma conceptuel complet, sérialisable en JSON."""

    model_config = ConfigDict(extra="forbid")

    name: str = "schema"
    version: int = 1
    description: str = ""
    entities: list[Entity] = Field(default_factory=list)
    relationships: list[Relationship] = Field(default_factory=list)
    concepts: list[Concept] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def _name_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("nom de schéma vide")
        return v

    # -- accès ------------------------------------------------------------
    def entity(self, name: str) -> Entity | None:
        return next((e for e in self.entities if e.name == name), None)

    @property
    def table_names(self) -> list[str]:
        return [e.name for e in self.entities]

    def relationships_of(self, table: str) -> list[Relationship]:
        return [r for r in self.relationships if table in (r.source, r.target)]

    def validate_schema(self) -> list[SchemaDiagnostic]:
        d: list[SchemaDiagnostic] = []
        names: set[str] = set()
        for e in self.entities:
            if not _IDENT.match(e.name):
                d.append(SchemaDiagnostic(severity="error", code="BAD_NAME",
                                          message=f"Nom d'entité invalide « {e.name} »", entity=e.name))
            if e.name.lower() in names:
                d.append(SchemaDiagnostic(severity="error", code="DUPLICATE_ENTITY",
                                          message=f"Entité dupliquée « {e.name} »", entity=e.name))
            names.add(e.name.lower())
            attrs: set[str] = set()
            for a in e.attributes:
                if not _IDENT.match(a.name):
                    d.append(SchemaDiagnostic(severity="error", code="BAD_NAME",
                                              message=f"Nom d'attribut invalide « {e.name}.{a.name} »", entity=e.name))
                if a.name.lower() in attrs:
                    d.append(SchemaDiagnostic(severity="error", code="DUPLICATE_ATTRIBUTE",
                                              message=f"Attribut dupliqué « {e.name}.{a.name} »", entity=e.name))
                attrs.add(a.name.lower())
                if a.primary_key and a.nullable:
                    d.append(SchemaDiagnostic(severity="warning", code="NULLABLE_PK",
                                              message=f"Clé primaire nullable « {e.name}.{a.name} » (forcée à NOT NULL)",
                                              entity=e.name))
            if not e.attributes:
                d.append(SchemaDiagnostic(severity="error", code="NO_ATTRIBUTE",
                                          message=f"L'entité « {e.name} » n'a aucun attribut", entity=e.name))
            elif not e.primary_key:
                d.append(SchemaDiagnostic(severity="warning", code="NO_PRIMARY_KEY",
                                          message=f"L'entité « {e.name} » n'a pas de clé primaire", entity=e.name))
        for r in self.relationships:
            src, tgt = self.entity(r.source), self.entity(r.target)
            if src is None or tgt is None:
                d.append(SchemaDiagnostic(severity="error", code="UNKNOWN_ENTITY",
                                          message=f"Relation {r.label} : entité inconnue", entity=r.source))
                continue
            sa, ta = src.attribute(r.source_attribute), tgt.attribute(r.target_attribute)
            if sa is None or ta is None:
                d.append(SchemaDiagnostic(severity="error", code="UNKNOWN_ATTRIBUTE",
                                          message=f"Relation {r.label} : attribut inconnu", entity=r.source))
            elif sa.type != ta.type:
                d.append(SchemaDiagnostic(severity="error", code="FK_TYPE_MISMATCH",
                                          message=f"Relation {r.label} : types incompatibles {sa.type} / {ta.type}",
                                          entity=r.source))
            elif not (ta.primary_key or ta.unique):
                d.append(SchemaDiagnostic(severity="warning", code="FK_TARGET_NOT_UNIQUE",
                                          message=f"Relation {r.label} : la cible n'est ni clé primaire ni unique",
                                          entity=r.target))
        return d

    def has_errors(self) -> bool:
        return any(x.severity == "error" for x in self.validate_schema())
