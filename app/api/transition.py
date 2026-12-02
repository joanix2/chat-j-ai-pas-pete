"""Réseau de transition pas à pas : l'état est reconstruit par rejeu de la trajectoire (sans état serveur)."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, Field

from ..core.decision.heuristic import HeuristicDecisionModel
from ..core.nodes import normalize_ast
from ..core.transition import LimitsError, TransitionEngine, TransitionError
from ..services import compile_and_run, compiled_grammar, derivation_context, http_error, resolve_schema
from .generation import InputRequest, Limits, prepare_input
from .grammar import GrammarRequest

router = APIRouter(prefix="/api/transition", tags=["transition"])


class TransitionRequest(GrammarRequest, Limits, InputRequest):
    trajectory: list[str] = Field(default_factory=list, description="Identifiants d'actions déjà appliquées")
    action: str | None = Field(None, description="Action à appliquer (étape)")
    explain: bool = Field(False, description="Ajoute les facteurs du modèle heuristique pour chaque action")


def _session(req: TransitionRequest):
    c = compiled_grammar(req.grammar, req.start)
    schema = resolve_schema(req.schema_)
    input_ctx, _ = prepare_input(req, schema, req.grammar)
    engine = TransitionEngine(derivation_context(schema, input_ctx), req.max_depth, req.max_nodes)
    try:
        state = engine.initial_state(c)
    except LimitsError as e:
        raise http_error(422, f"Limites infaisables : {e}") from None
    try:
        for aid in req.trajectory:
            state = engine.transition(state, engine.action_by_id(state, aid))
    except TransitionError as e:
        raise http_error(409, f"Trajectoire invalide : {e}") from None
    return c, schema, input_ctx, engine, state


def _response(c, schema, input_ctx, engine, state, req, applied=None) -> dict[str, Any]:
    allowed, forbidden = engine.available_actions_and_forbidden(state)
    actions = [a.to_dict() for a in allowed]
    if req.explain and allowed:
        model = HeuristicDecisionModel(input_ctx, greedy=True)
        for d, ex in zip(actions, model.explain(state, allowed)):
            d["explanation"] = {"weight": ex["weight"], "factors": ex["factors"]}
    out = {"state": {**engine.describe(state), "tree": state.tree(), "trajectory": [a.id for a in state.trajectory]},
           "actions": actions,
           "forbidden": [{"id": a.id, "label": a.label, "reason": r} for a, r in forbidden[:100]],
           "dead_end": engine.is_dead_end(state), "applied": applied.to_dict() if applied else None}
    if out["state"]["terminal"]:
        ast = normalize_ast(c.grammar, state.tree())
        out["ast"] = ast
        out["compiled"] = compile_and_run(ast, schema, True)
    return jsonable_encoder(out)


@router.post("/init")
def init(req: TransitionRequest) -> dict[str, Any]:
    return _response(*_session(req), req)


@router.post("/actions")
def actions(req: TransitionRequest) -> dict[str, Any]:
    return _response(*_session(req), req)


@router.post("/step")
def step(req: TransitionRequest) -> dict[str, Any]:
    c, schema, input_ctx, engine, state = _session(req)
    if not req.action:
        raise http_error(422, "`action` requis")
    try:
        action = engine.action_by_id(state, req.action)
        state = engine.transition(state, action)
    except TransitionError as e:
        raise http_error(409, str(e)) from None
    return _response(c, schema, input_ctx, engine, state, req, applied=action)
