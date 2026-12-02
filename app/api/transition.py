from __future__ import annotations

from fastapi import APIRouter, HTTPException

from ..core.transition import InvalidActionError, LimitsError, State, TransitionEngine, TransitionError
from ..schemas.common import ActionOut
from ..schemas.transition import (
    PendingOut,
    StateOut,
    TransitionActionsRequest,
    TransitionInitRequest,
    TransitionResponse,
    TransitionStepRequest,
)
from .deps import http_error, require_compiled

router = APIRouter(prefix="/api/transition", tags=["transition"])


def _state_out(state: State) -> StateOut:
    focus = state.focus
    return StateOut(
        start=state.grammar.start or "", max_depth=state.max_depth, max_nodes=state.max_nodes,
        tree=state.tree(), expression=state.expression(partial=True), depth=state.depth,
        node_count=state.node_count,
        pending=[PendingOut(node_id=i, symbol=state.nodes[i].symbol, depth=state.nodes[i].depth)
                 for i in state.pending],
        trajectory=[a.production_id for a in state.trajectory],
        terminal=not state.pending, focus_node_id=focus.id if focus else None,
    )


def _response(engine: TransitionEngine, state: State, applied=None) -> TransitionResponse:
    return TransitionResponse(
        state=_state_out(state),
        actions=[ActionOut.model_validate(a) for a in engine.available_actions(state)],
        applied=ActionOut.model_validate(applied) if applied else None,
    )


def _init(req: TransitionInitRequest) -> tuple[TransitionEngine, State]:
    compiled = require_compiled(req)
    engine = TransitionEngine(req.max_depth, req.max_nodes)
    try:
        return engine, engine.initial_state(compiled)
    except LimitsError as e:
        raise http_error(422, str(e)) from None


def _replayed(req: TransitionActionsRequest) -> tuple[TransitionEngine, State]:
    engine, state = _init(req)
    try:
        for pid in req.trajectory:
            state = engine.transition(state, engine.action_by_id(state, pid))
    except InvalidActionError as e:
        raise http_error(409, f"Trajectoire invalide : {e}") from None
    return engine, state


@router.post("/init", response_model=TransitionResponse)
def init(req: TransitionInitRequest) -> TransitionResponse:
    engine, state = _init(req)
    return _response(engine, state)


@router.post("/actions", response_model=TransitionResponse)
def actions(req: TransitionActionsRequest) -> TransitionResponse:
    engine, state = _replayed(req)
    return _response(engine, state)


@router.post("/step", response_model=TransitionResponse)
def step(req: TransitionStepRequest) -> TransitionResponse:
    engine, state = _replayed(req)
    try:
        action = engine.action_by_id(state, req.action)
        state = engine.transition(state, action)
    except TransitionError as e:
        raise HTTPException(409, {"message": str(e), "diagnostics": []}) from None
    return _response(engine, state, applied=action)
