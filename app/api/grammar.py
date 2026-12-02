"""Grammaires : validation, compilation, graphe, exemples."""
from __future__ import annotations

import json

from fastapi import APIRouter
from pydantic import BaseModel, Field

from ..core.compiler import build_graph, rule_summaries
from ..services import EXAMPLES_DIR, compiled_grammar, diagnostics

router = APIRouter(prefix="/api", tags=["grammaire"])


class GrammarRequest(BaseModel):
    grammar: str = Field(max_length=100_000, description="Texte BNF")
    start: str | None = Field(None, description="Symbole initial (défaut : @start ou première règle)")


@router.post("/grammar/validate")
def validate_grammar(req: GrammarRequest) -> dict:
    c = compiled_grammar(req.grammar, req.start, require_ok=False)
    return {"ok": c.ok, "start": c.start, "grammar_id": c.grammar_id, "diagnostics": diagnostics(c)}


@router.post("/grammar/compile")
def compile_endpoint(req: GrammarRequest) -> dict:
    c = compiled_grammar(req.grammar, req.start, require_ok=False)
    return {"ok": c.ok, "start": c.start, "grammar_id": c.grammar_id, "diagnostics": diagnostics(c),
            "rules": rule_summaries(c) if c.ok else [], "has_ast_rules": c.grammar.has_ast_rules if c.ok else False}


@router.post("/grammar/graph")
def graph_endpoint(req: GrammarRequest) -> dict:
    c = compiled_grammar(req.grammar, req.start, require_ok=False)
    # le graphe reste affichable quand la grammaire a des erreurs (règles indéfinies, non productives...)
    try:
        graph = build_graph(c) if c.grammar is not None else {"nodes": [], "edges": []}
    except Exception:  # noqa: BLE001 - grammaire trop incohérente pour être dessinée
        graph = {"nodes": [], "edges": []}
    return {"ok": c.ok, "start": c.start, "grammar_id": c.grammar_id, "diagnostics": diagnostics(c), **graph}


@router.get("/examples")
def examples() -> list[dict]:
    """Grammaires de `examples/*.bnf` ; un commentaire `# weights: {...}` fournit des poids par défaut."""
    out = []
    for path in sorted(EXAMPLES_DIR.glob("*.bnf")):
        text = path.read_text(encoding="utf-8")
        first = next((ln for ln in text.splitlines() if ln.strip()), "")
        weights = {}
        for line in text.splitlines():
            if line.startswith("# weights:"):
                weights = json.loads(line.removeprefix("# weights:"))
        c = compiled_grammar(text, None, require_ok=False)
        out.append({"id": path.stem, "name": path.stem, "grammar": text, "start": c.start, "weights": weights,
                    "description": first.lstrip("#").strip() if first.startswith("#") else "",
                    "uses_input": "@input." in text})
    out.sort(key=lambda e: (e["id"] != "relational_input", e["id"]))
    return out
