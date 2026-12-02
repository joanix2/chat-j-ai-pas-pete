from __future__ import annotations

from pydantic import Field

from .common import ApiModel, DiagnosticOut


class ValidateResponse(ApiModel):
    ok: bool
    start: str | None
    grammar_id: str
    diagnostics: list[DiagnosticOut]


class ProductionInfo(ApiModel):
    id: str
    index: int
    text: str
    label: str | None = None
    recursive: bool


class RuleInfo(ApiModel):
    name: str
    productions: list[ProductionInfo]
    productive: bool
    reachable: bool
    recursive: bool
    min_depth: int | None
    min_nodes: int | None


class CompileResponse(ValidateResponse):
    rules: list[RuleInfo]
    has_ast_rules: bool


class GraphNode(ApiModel):
    id: str
    kind: str  # nonterminal | production | terminal
    label: str
    rule: str | None = None
    index: int | None = None
    production_id: str | None = None
    text: str | None = None
    ast_label: str | None = None
    start: bool = False
    undefined: bool = False
    recursive: bool = False
    productive: bool | None = None
    reachable: bool | None = None
    empty: bool = False
    min_depth: int | None = None
    min_nodes: int | None = None


class GraphEdge(ApiModel):
    id: str
    source: str
    target: str
    kind: str  # alternative | sequence
    order: int
    recursive: bool


class GraphResponse(ValidateResponse):
    nodes: list[GraphNode]
    edges: list[GraphEdge]


class ExampleOut(ApiModel):
    id: str
    name: str
    description: str
    grammar: str
    start: str | None = None
    weights: dict[str, float] = Field(default_factory=dict)
