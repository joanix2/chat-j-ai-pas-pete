"""Chat : questions en langage naturel traitées par le pipeline commun, conversations persistées localement.

Chaque réponse est le résultat de `services.answer_question` (Syntaxe -> Sémantique -> Contexte -> Fournisseurs ->
Décision <-> Transition -> AST -> Compilation -> SQLite -> Réponse). Rien n'est rédigé hors de ce pipeline : la
reformulation et le programme sont dérivés de l'AST, les résultats viennent de l'exécution.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, Field

from ..core.decision.factory import MODEL_NAMES
from ..services import answer_question, http_error, workspace

router = APIRouter(tags=["chat"])


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    schema_name: str | None = Field(None, description="Schéma métier ; défaut : schéma actif")
    model: str = Field("heuristic", description=" | ".join(MODEL_NAMES))
    neural_id: str | None = None
    greedy: bool = True
    encoder: str = Field("none", description="Encodeur de la recherche sémantique (none, char_ngrams, ...)")
    execute: bool = True
    grammars: list[str] | None = None
    choices: list[str] = Field(default_factory=list, description="Modèle manuel : identifiants d'actions")
    seed: int = Field(0, ge=0)


def run_question(req: AskRequest) -> dict[str, Any]:
    if req.model not in MODEL_NAMES:
        raise http_error(422, f"modèle inconnu : {req.model}")
    ws = workspace()
    name = req.schema_name or ws.active
    if not ws.has_schema(name):
        raise http_error(404, f"schéma inconnu : {name}")
    try:
        out = answer_question(req.question, ws.get_schema(name), model=req.model, neural_id=req.neural_id,
                              greedy=req.greedy, grammars=req.grammars, execute=req.execute, encoder=req.encoder,
                              choices=req.choices, seed=req.seed)
    except ValueError as e:  # options invalides (encodeur inconnu, grammaire absente...)
        raise http_error(422, str(e)) from None
    return jsonable_encoder(out)


@router.post("/api/answer")
def answer(req: AskRequest) -> dict[str, Any]:
    """Réponse sans conversation (onglets Décision et Syntaxe, scripts)."""
    return run_question(req)


# -- conversations ----------------------------------------------------------------------------------------------
class ConversationRequest(BaseModel):
    title: str = Field("Nouvelle conversation", max_length=200)
    schema_name: str | None = None
    model: str = "heuristic"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _get(conv_id: str) -> dict[str, Any]:
    doc = workspace().store.get(conv_id)
    if doc is None or doc["kind"] != "conversation":
        raise http_error(404, "conversation introuvable")
    return doc


@router.get("/api/chat/conversations")
def conversations() -> list[dict[str, Any]]:
    return workspace().store.list("conversation")


@router.post("/api/chat/conversations")
def create(req: ConversationRequest) -> dict[str, Any]:
    payload = {"schema_name": req.schema_name or workspace().active, "model": req.model, "messages": []}
    return workspace().store.put("conversation", req.title, payload)


@router.get("/api/chat/conversations/{conv_id}")
def get(conv_id: str) -> dict[str, Any]:
    return _get(conv_id)


@router.patch("/api/chat/conversations/{conv_id}")
def rename(conv_id: str, req: ConversationRequest) -> dict[str, Any]:
    doc = _get(conv_id)
    return workspace().store.put("conversation", req.title, doc["payload"], conv_id)


@router.delete("/api/chat/conversations/{conv_id}")
def delete(conv_id: str) -> dict[str, bool]:
    _get(conv_id)
    workspace().store.delete(conv_id)
    return {"ok": True}


@router.post("/api/chat/conversations/{conv_id}/messages")
def post_message(conv_id: str, req: AskRequest) -> dict[str, Any]:
    doc = _get(conv_id)
    payload = doc["payload"]
    response = run_question(req)
    payload["messages"] += [{"role": "user", "content": req.question, "at": _now()},
                            {"role": "assistant", "at": _now(), "response": response}]
    payload["schema_name"] = response.get("schema") or req.schema_name or payload.get("schema_name")
    payload["model"] = req.model
    title = doc["name"]
    if title == "Nouvelle conversation":
        title = req.question[:60] + ("…" if len(req.question) > 60 else "")
    saved = workspace().store.put("conversation", title, payload, conv_id)
    return {"conversation": {k: saved[k] for k in ("id", "name", "updated_at")}, "response": response}
