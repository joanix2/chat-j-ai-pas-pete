from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter

from ..core.compiler import build_graph, compile_grammar, rule_summaries
from ..schemas.common import GrammarRequest, to_diagnostics
from ..schemas.grammar import CompileResponse, ExampleOut, GraphResponse, ValidateResponse
from .deps import get_compiled

router = APIRouter(prefix="/api", tags=["grammar"])

EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples"


@router.post("/grammar/validate", response_model=ValidateResponse)
def validate_grammar(req: GrammarRequest) -> ValidateResponse:
    c = get_compiled(req)
    return ValidateResponse(ok=c.ok, start=c.start, grammar_id=c.grammar_id,
                            diagnostics=to_diagnostics(c.diagnostics))


@router.post("/grammar/compile", response_model=CompileResponse)
def compile_endpoint(req: GrammarRequest) -> CompileResponse:
    c = get_compiled(req)
    return CompileResponse(ok=c.ok, start=c.start, grammar_id=c.grammar_id,
                           diagnostics=to_diagnostics(c.diagnostics),
                           rules=rule_summaries(c), has_ast_rules=c.grammar.has_ast_rules)


@router.post("/grammar/graph", response_model=GraphResponse)
def graph_endpoint(req: GrammarRequest) -> GraphResponse:
    c = get_compiled(req)
    return GraphResponse(ok=c.ok, start=c.start, grammar_id=c.grammar_id,
                         diagnostics=to_diagnostics(c.diagnostics), **build_graph(c))


@router.get("/examples", response_model=list[ExampleOut])
def examples() -> list[ExampleOut]:
    """Exemples de `examples/*.bnf` ; un commentaire `# weights: {...}` fournit des pondérations par défaut."""
    out: list[ExampleOut] = []
    for path in sorted(EXAMPLES_DIR.glob("*.bnf")):
        text = path.read_text(encoding="utf-8")
        first = next((ln for ln in text.splitlines() if ln.strip()), "")
        description = first.lstrip("#").strip() if first.startswith("#") else ""
        weights = {}
        for line in text.splitlines():
            if line.startswith("# weights:"):
                weights = json.loads(line.removeprefix("# weights:"))
        out.append(ExampleOut(id=path.stem, name=path.stem, description=description, grammar=text,
                              start=compile_grammar(text).start, weights=weights))
    out.sort(key=lambda e: e.id != "sql")  # SQL en premier, puis ordre alphabétique
    return out
