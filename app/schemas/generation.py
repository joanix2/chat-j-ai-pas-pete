from __future__ import annotations

from typing import Literal

from pydantic import Field, field_validator

from .common import ActionOut, ApiModel, AstNodeOut, GrammarRequest, Limits, TreeNodeOut


class GenerateRequest(GrammarRequest, Limits):
    count: int = Field(1, ge=1, le=200, description="Nombre d'arbres")
    seed: int | None = Field(None, ge=0, lt=2**31, description="Graine ; l'arbre i utilise seed + i")
    weights: dict[str, float] = Field(default_factory=dict, description="Poids par identifiant de production")

    @field_validator("weights")
    @classmethod
    def _non_negative(cls, v: dict[str, float]) -> dict[str, float]:
        for key, w in v.items():
            if not (w >= 0 and w != float("inf")):
                raise ValueError(f"poids invalide pour {key} : {w}")
        return v


class StepOut(ApiModel):
    step: int
    node_id: int
    rule: str
    pending: list[str]
    available: list[ActionOut]
    selected: ActionOut
    selected_index: int
    node_depth: int
    depth: int
    node_count: int


class GenerationOut(ApiModel):
    index: int
    seed: int
    start: str
    expression: str
    tree: TreeNodeOut
    ast: AstNodeOut | None
    depth: int
    node_count: int
    trajectory: list[StepOut]


class GenerateResponse(ApiModel):
    grammar_id: str
    start: str
    seed: int
    max_depth: int
    max_nodes: int
    weights: dict[str, float]
    generations: list[GenerationOut]


class ExportRequest(GenerateRequest):
    format: Literal["json", "jsonl"] = "json"
    include_grammar: bool = Field(True, description="Inclut le texte de la grammaire (sinon seulement son identifiant)")


class DatasetExample(ApiModel):
    """Un exemple d'entraînement : (grammaire, arbre, expression, trajectoire de décisions)."""

    grammar_id: str
    grammar: str | None = None
    start: str
    seed: int
    index: int
    max_depth: int
    max_nodes: int
    weights: dict[str, float]
    expression: str
    tree: TreeNodeOut
    ast: AstNodeOut | None
    depth: int
    node_count: int
    trajectory: list[StepOut]


class DatasetOut(ApiModel):
    version: int = 1
    grammar_id: str
    grammar: str | None = None
    count: int
    examples: list[DatasetExample]
