"""Persistance de documents (grammaires, analyses NLP, exécutions) dans la base locale de l'application."""
from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from ..persistence import StoreError
from ..services import http_error, workspace

router = APIRouter(prefix="/api/store", tags=["persistance"])

Kind = Literal["grammar", "analysis", "run"]


class SaveRequest(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    payload: Any
    id: str | None = None


@router.get("/{kind}")
def list_documents(kind: Kind) -> list[dict[str, Any]]:
    return workspace().store.list(kind)


@router.post("/{kind}")
def save_document(kind: Kind, req: SaveRequest) -> dict[str, Any]:
    try:
        return workspace().store.put(kind, req.name, req.payload, req.id)
    except StoreError as e:
        raise http_error(422, str(e)) from None


@router.get("/{kind}/{doc_id}")
def get_document(kind: Kind, doc_id: str) -> dict[str, Any]:
    doc = workspace().store.get(doc_id)
    if doc is None or doc["kind"] != kind:
        raise http_error(404, "Document introuvable")
    return doc


@router.delete("/{kind}/{doc_id}")
def delete_document(kind: Kind, doc_id: str) -> dict[str, bool]:
    doc = workspace().store.get(doc_id)
    if doc is None or doc["kind"] != kind:
        raise http_error(404, "Document introuvable")
    workspace().store.delete(doc_id)
    return {"ok": True}
