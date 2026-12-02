"""Dépendances communes des routeurs."""
from __future__ import annotations

from functools import lru_cache

from fastapi import HTTPException

from ..core.compiler import CompiledGrammar, compile_grammar
from ..schemas.common import ErrorResponse, GrammarRequest, to_diagnostics


@lru_cache(maxsize=128)
def _compile_cached(text: str, start: str | None) -> CompiledGrammar:
    return compile_grammar(text, start)


def get_compiled(req: GrammarRequest) -> CompiledGrammar:
    return _compile_cached(req.grammar, req.start or None)


def require_compiled(req: GrammarRequest) -> CompiledGrammar:
    compiled = get_compiled(req)
    if not compiled.ok:
        raise HTTPException(422, ErrorResponse(
            message="La grammaire contient des erreurs", diagnostics=to_diagnostics(compiled.diagnostics)
        ).model_dump())
    return compiled


def http_error(status: int, message: str) -> HTTPException:
    return HTTPException(status, ErrorResponse(message=message).model_dump())
