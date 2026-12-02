from __future__ import annotations

import secrets
from typing import Any

from fastapi import APIRouter
from fastapi.responses import Response

from ..core.generator import GenerationConfig, generate, unknown_weight_keys
from ..core.transition import LimitsError
from ..schemas.generation import (
    DatasetExample,
    DatasetOut,
    ExportRequest,
    GenerateRequest,
    GenerateResponse,
    GenerationOut,
)
from .deps import http_error, require_compiled

router = APIRouter(prefix="/api", tags=["generation"])


def _run(req: GenerateRequest) -> tuple[Any, int, list[Any]]:
    compiled = require_compiled(req)
    unknown = unknown_weight_keys(compiled, req.weights)
    if unknown:
        raise http_error(422, f"Pondérations pour des productions inconnues : {', '.join(unknown)}")
    seed = req.seed if req.seed is not None else secrets.randbelow(2**31 - req.count)
    config = GenerationConfig(req.count, req.max_depth, req.max_nodes, seed, dict(req.weights))
    try:
        return compiled, seed, generate(compiled, config)
    except LimitsError as e:
        raise http_error(422, str(e)) from None


@router.post("/generate", response_model=GenerateResponse)
def generate_endpoint(req: GenerateRequest) -> GenerateResponse:
    compiled, seed, generations = _run(req)
    return GenerateResponse(
        grammar_id=compiled.grammar_id, start=compiled.start, seed=seed,
        max_depth=req.max_depth, max_nodes=req.max_nodes, weights=req.weights,
        generations=[GenerationOut.model_validate(g) for g in generations],
    )


@router.post("/export")
def export_endpoint(req: ExportRequest) -> Response:
    compiled, seed, generations = _run(req)
    examples = [
        DatasetExample(
            grammar_id=compiled.grammar_id, max_depth=req.max_depth,
            max_nodes=req.max_nodes, weights=req.weights,
            grammar=req.grammar if req.include_grammar and req.format == "jsonl" else None,
            **GenerationOut.model_validate(g).model_dump(),
        )
        for g in generations
    ]
    if req.format == "jsonl":
        body = "\n".join(e.model_dump_json() for e in examples) + "\n"
        media = "application/x-ndjson"
    else:
        body = DatasetOut(
            grammar_id=compiled.grammar_id, grammar=req.grammar if req.include_grammar else None,
            count=len(examples), examples=examples,
        ).model_dump_json(indent=2)
        media = "application/json"
    filename = f"dataset_{compiled.grammar_id}_seed{seed}.{req.format}"
    return Response(body, media_type=media,
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})
