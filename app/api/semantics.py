"""Recherche sémantique sur le schéma métier : scores réels de chaque signal (lexical, synonymes, orthographe,
embedding, structure du graphe UML), jamais de score inventé ; un encodeur indisponible est signalé, pas remplacé."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, Field

from ..core.semantics.encoders import EncoderUnavailable, encoder_status, get_text_encoder
from ..core.semantics.search import DEFAULT_WEIGHTS, SemanticSearch, schema_concepts
from ..services import analyze_question, http_error, workspace

router = APIRouter(prefix="/api/semantics", tags=["sémantique"])


class SearchRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    schema_name: str | None = None
    encoder: str = "none"
    encoder_model: str | None = None
    weights: dict[str, float] = Field(default_factory=dict)
    top_k: int = Field(5, ge=1, le=50)
    min_score: float = Field(0.45, ge=0, le=1)
    mode: str = Field("question", description="question (fragments) | phrase (la phrase entière)")


def _schema(name: str | None):
    ws = workspace()
    try:
        return ws.get_schema(name)
    except KeyError as e:
        raise http_error(404, str(e)) from None


@router.get("/encoders")
def encoders() -> dict[str, Any]:
    return {"encoders": encoder_status(), "weights": DEFAULT_WEIGHTS}


@router.get("/concepts")
def concepts(schema_name: str | None = None) -> list[dict[str, Any]]:
    return [c.to_dict() for c in schema_concepts(_schema(schema_name))]


@router.post("/search")
def search(req: SearchRequest) -> dict[str, Any]:
    from spacy.lang.fr.stop_words import STOP_WORDS

    unknown = set(req.weights) - set(DEFAULT_WEIGHTS)
    if unknown:
        raise http_error(422, f"composantes inconnues : {', '.join(sorted(unknown))}")
    schema = _schema(req.schema_name)
    try:
        enc = get_text_encoder(req.encoder, req.encoder_model)
    except (EncoderUnavailable, ValueError) as e:
        raise http_error(422, f"encodeur indisponible : {e}") from None
    engine = SemanticSearch(schema, enc, req.weights)
    if req.mode == "phrase":
        from ..core.semantics.search import Fragment

        results = engine.score_fragments([Fragment(req.text, 0, len(req.text), None)], req.top_k)
    else:
        analysis = analyze_question(req.text, None, schema)
        results = engine.search(req.text, analysis.tokens, req.top_k, req.min_score, stop_words=STOP_WORDS)
    return {"schema": schema.name, "encoder": req.encoder, "weights": engine.weights, "results": results}
