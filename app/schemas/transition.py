from __future__ import annotations

from pydantic import Field

from .common import ActionOut, ApiModel, GrammarRequest, Limits, TreeNodeOut


class TransitionInitRequest(GrammarRequest, Limits):
    pass


class TransitionActionsRequest(TransitionInitRequest):
    trajectory: list[str] = Field(default_factory=list, max_length=5000,
                                  description="Identifiants des productions déjà appliquées, dans l'ordre")


class TransitionStepRequest(TransitionActionsRequest):
    action: str = Field(description="Identifiant de la production à appliquer (ex. « Table#1 »)")


class PendingOut(ApiModel):
    node_id: int
    symbol: str
    depth: int


class StateOut(ApiModel):
    start: str
    max_depth: int
    max_nodes: int
    tree: TreeNodeOut
    expression: str  # expression partielle : « ‹X› » marque un non-terminal en attente
    depth: int
    node_count: int
    pending: list[PendingOut]
    trajectory: list[str]
    terminal: bool
    focus_node_id: int | None


class TransitionResponse(ApiModel):
    state: StateOut
    actions: list[ActionOut]
    applied: ActionOut | None = None
