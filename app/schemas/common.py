"""Modèles Pydantic partagés par l'API."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ApiModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class GrammarRequest(ApiModel):
    grammar: str = Field(max_length=100_000, description="Texte BNF")
    start: str | None = Field(None, description="Symbole initial (défaut : @start ou première règle)")


class Limits(ApiModel):
    max_depth: int = Field(12, ge=0, le=200, description="Profondeur maximale (arêtes depuis la racine)")
    max_nodes: int = Field(200, ge=1, le=2000, description="Nombre maximal de nœuds")


class DiagnosticOut(ApiModel):
    severity: Literal["error", "warning", "info"]
    code: str
    message: str
    line: int | None = None
    column: int | None = None
    rule: str | None = None


class TreeNodeOut(ApiModel):
    id: int
    type: Literal["nonterminal", "terminal"]
    name: str
    production: str | None = None
    depth: int
    created: int
    expanded: int | None = None
    children: list[TreeNodeOut] = []


class AstNodeOut(ApiModel):
    id: int
    type: str
    value: str | None = None
    production: str | None = None
    children: list[AstNodeOut] = []


class ActionOut(ApiModel):
    node_id: int
    production_id: str
    rule: str
    index: int
    text: str


class ErrorResponse(ApiModel):
    message: str
    diagnostics: list[DiagnosticOut] = []


def to_diagnostics(items: list[Any]) -> list[DiagnosticOut]:
    return [DiagnosticOut.model_validate(d) for d in items]
