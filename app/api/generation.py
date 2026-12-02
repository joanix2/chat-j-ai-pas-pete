"""Génération d'arbres (AST) et export de jeux de données JSON / JSONL (avec données NLP)."""
from __future__ import annotations

import json
import secrets
from typing import Any, Literal

from fastapi import APIRouter
from fastapi.encoders import jsonable_encoder
from fastapi.responses import Response
from pydantic import BaseModel, Field, field_validator

from ..core.decision.factory import MODEL_NAMES, build_factory
from ..core.generator import GenerationConfig, GenerationError, generate, unknown_weight_keys
from ..core.nlp.models import NLPConfig
from ..core.transition import LimitsError, TransitionError
from ..schema.model import Schema
from ..services import (analyze_question, compile_and_run, compiled_grammar, derivation_context, http_error,
                        resolve_schema)
from .grammar import GrammarRequest

router = APIRouter(prefix="/api", tags=["génération"])


class Limits(BaseModel):
    max_depth: int = Field(12, ge=0, le=200, description="Profondeur maximale")
    max_nodes: int = Field(200, ge=1, le=2000, description="Nombre maximal de nœuds")


class InputRequest(BaseModel):
    """Entrée symbolique facultative : question en langage naturel ou contexte NLP déjà calculé."""

    question: str | None = Field(None, max_length=2000)
    nlp_config: NLPConfig | None = None
    input_context: dict[str, Any] | None = Field(None, description="Contexte symbolique (priorité sur `question`)")
    schema_: dict[str, Any] | None = Field(None, alias="schema")

    model_config = {"populate_by_name": True}


class GenerateRequest(GrammarRequest, Limits, InputRequest):
    count: int = Field(1, ge=1, le=200)
    seed: int | None = Field(None, ge=0, lt=2**31, description="Graine ; l'arbre i utilise seed + i")
    weights: dict[str, float] = Field(default_factory=dict)
    model: Literal["random", "weighted", "heuristic", "liquid", "neural"] = "random"
    greedy: bool = Field(False, description="Modèles heuristique/neuronal : prend l'action la mieux notée")
    neural_id: str | None = None
    max_backtracks: int = Field(200, ge=0, le=5000)
    compile: bool = True
    execute: bool = False

    @field_validator("weights")
    @classmethod
    def _non_negative(cls, v: dict[str, float]) -> dict[str, float]:
        for key, w in v.items():
            if not (w >= 0 and w != float("inf")):
                raise ValueError(f"poids invalide pour {key} : {w}")
        return v


class ExportRequest(GenerateRequest):
    format: Literal["json", "jsonl"] = "jsonl"
    include_grammar: bool = True
    include_nlp: bool = True
    questions: list[str] = Field(default_factory=list, description="Plusieurs questions : count dérivations chacune")


def prepare_input(req: InputRequest, schema: Schema, grammar_text: str) -> tuple[dict | None, Any]:
    """Retourne (contexte symbolique, analyse NLP ou None)."""
    analysis = None
    ctx = req.input_context
    if ctx is None and req.question:
        analysis = analyze_question(req.question, req.nlp_config, schema)
        ctx = analysis.context
    if ctx is None and "@input." in grammar_text:
        raise http_error(422, "Cette grammaire utilise @input.* : fournir `question` ou `input_context`")
    return ctx, analysis


def step_dict(s: Any) -> dict[str, Any]:
    return {"step": s.step, "node_id": s.node_id, "rule": s.rule, "kind": s.kind, "pending": s.pending,
            "available": [a.to_dict() for a in s.available],
            "forbidden": [{"id": a.id, "label": a.label, "reason": r} for a, r in s.forbidden[:50]],
            "selected": s.selected.to_dict(), "selected_index": s.selected_index, "node_depth": s.node_depth,
            "depth": s.depth, "node_count": s.node_count, "bindings": s.bindings, "probabilities": s.probabilities}


def generation_dict(g: Any, schema: Schema, compile_: bool, execute: bool) -> dict[str, Any]:
    out = {"index": g.index, "seed": g.seed, "start": g.start, "expression": g.expression, "tree": g.tree,
           "ast": g.ast, "depth": g.depth, "node_count": g.node_count, "backtracks": g.backtracks,
           "trajectory": [step_dict(s) for s in g.trajectory]}
    if compile_:
        out["compiled"] = compile_and_run(g.ast, schema, execute)
    return jsonable_encoder(out)


def run_generation(req: GenerateRequest, input_ctx: dict | None, schema: Schema,
                   seed: int | None = None, count: int | None = None):
    c = compiled_grammar(req.grammar, req.start)
    unknown = unknown_weight_keys(c, req.weights)
    if unknown:
        raise http_error(422, f"Pondérations pour des productions inconnues : {', '.join(unknown)}")
    seed = seed if seed is not None else (req.seed if req.seed is not None else secrets.randbelow(2**31 - req.count))
    config = GenerationConfig(count or req.count, req.max_depth, req.max_nodes, seed=seed,
                              weights=dict(req.weights), max_backtracks=req.max_backtracks)
    try:
        factory = build_factory(req.model, req.weights, input_ctx, req.greedy, req.neural_id)
        ctx = derivation_context(schema, input_ctx)
        return c, seed, generate(c, config, model_factory=factory, context=ctx)
    except (LimitsError, GenerationError, TransitionError, ValueError) as e:
        raise http_error(422, f"Génération impossible : {e}") from None


@router.get("/decision-models")
def decision_models() -> list[str]:
    return list(MODEL_NAMES)


@router.post("/generate")
def generate_endpoint(req: GenerateRequest) -> dict[str, Any]:
    schema = resolve_schema(req.schema_)
    input_ctx, analysis = prepare_input(req, schema, req.grammar)
    c, seed, gens = run_generation(req, input_ctx, schema)
    return jsonable_encoder({
        "grammar_id": c.grammar_id, "start": c.start, "seed": seed, "max_depth": req.max_depth,
        "max_nodes": req.max_nodes, "weights": req.weights, "model": req.model, "question": req.question,
        "input_context": input_ctx, "analysis": analysis.model_dump(mode="json") if analysis else None,
        "generations": [generation_dict(g, schema, req.compile, req.execute) for g in gens]})


def export_records(req: ExportRequest) -> list[dict[str, Any]]:
    schema = resolve_schema(req.schema_)
    questions: list[str | None] = list(req.questions) or [req.question]
    records: list[dict[str, Any]] = []
    for qi, q in enumerate(questions):
        sub = req.model_copy(update={"question": q})
        input_ctx, analysis = prepare_input(sub, schema, req.grammar)
        c, seed, gens = run_generation(sub, input_ctx, schema, seed=(req.seed or 0) + qi * 1000 if req.seed is not None
                                       else None)
        nlp = None
        if analysis is not None and req.include_nlp:
            a = analysis.model_dump(mode="json")
            nlp = {k: a[k] for k in ("original", "normalized", "working", "language", "reference_date", "tokens",
                                     "entities", "corrections", "candidates", "schema_links", "unrecognized")}
        for g in gens:
            d = generation_dict(g, schema, True, True)
            comp = d.get("compiled", {})
            records.append({
                "version": 2, "grammar_id": c.grammar_id, "grammar": req.grammar if req.include_grammar else None,
                "start": c.start, "seed": g.seed, "index": g.index, "decision_model": req.model,
                "max_depth": req.max_depth, "max_nodes": req.max_nodes, "weights": req.weights,
                "question": q, "nlp": nlp, "symbolic_context": input_ctx if req.include_nlp else None,
                "expression": d["expression"], "ast": d["ast"], "tree": d["tree"], "depth": d["depth"],
                "node_count": d["node_count"], "backtracks": d["backtracks"],
                "actions": [{"step": s["step"], "rule": s["rule"], "kind": s["kind"], "available": s["available"],
                             "forbidden": s["forbidden"], "selected": s["selected"]["id"],
                             "selected_index": s["selected_index"]} for s in d["trajectory"]],
                "compiled": comp, "execution": comp.get("result") or comp.get("value"),
                # Les trajectoires sont produites par un modèle de décision, pas annotées par un humain :
                # elles ne constituent pas une vérité terrain.
                "validation": {"ground_truth": False, "derivation_valid": True, "compiled": bool(comp.get("ok")),
                               "executed": "result" in comp or "value" in comp},
            })
    return records


@router.post("/export")
def export_endpoint(req: ExportRequest) -> Response:
    records = export_records(req)
    if req.format == "jsonl":
        body = "\n".join(json.dumps(r, ensure_ascii=False, default=str) for r in records) + "\n"
        media = "application/x-ndjson"
    else:
        body = json.dumps({"version": 2, "count": len(records), "examples": records}, ensure_ascii=False,
                          indent=2, default=str)
        media = "application/json"
    name = f"dataset_{records[0]['grammar_id']}.{req.format}" if records else f"dataset.{req.format}"
    return Response(body, media_type=media, headers={"Content-Disposition": f'attachment; filename="{name}"'})
