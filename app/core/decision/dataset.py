"""Jeu de trajectoires de décision partagé par tous les modèles (mêmes données, même moteur de transition).

Étiquettes : produites par un **modèle enseignant** (`HeuristicDecisionModel` glouton), puis filtrées par validité
(dérivation complète, AST compilable). Ce ne sont pas des étiquettes humaines : les métriques mesurent la fidélité à
l'enseignant et la validité exécutable, pas une exactitude absolue. Les questions viennent de `questions.py`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from ...schema.model import Schema
from ..compiler import compile_grammar
from ..generator import GenerationConfig, generate, replay
from ..nlp.models import NLPConfig
from ..nlp.pipeline import NLPPipeline
from ..providers.registry import Context
from .features import D_DIM, S_DIM, Featurizer, QuestionEncoder
from .heuristic import HeuristicDecisionModel

DEFAULT_GRAMMAR = Path(__file__).resolve().parents[3] / "examples" / "relational_input.bnf"


def ast_key(ast: dict[str, Any] | None) -> str:
    """Forme canonique d'un AST (sans identifiants de nœuds) pour tester l'égalité structurelle."""
    if not ast:
        return ""

    def rec(n: dict[str, Any]) -> Any:
        cand = n.get("candidate")
        return [n.get("type"), n.get("value"), cand and cand.get("id"), [rec(c) for c in n.get("children", [])]]

    return json.dumps(rec(ast), ensure_ascii=False, sort_keys=True)


def ast_depth(ast: dict[str, Any] | None) -> int:
    if not ast:
        return 0
    return 1 + max((ast_depth(c) for c in ast.get("children", [])), default=0)


@dataclass
class Trace:
    """Une dérivation enseignante complète d'une question."""

    question: str
    schema: str
    template: str
    deep: bool
    context: dict[str, Any]  # contexte symbolique (NLP)
    z: np.ndarray  # (Q,)
    X: np.ndarray  # (T, S_DIM + D_DIM)
    cands: list[np.ndarray]  # T matrices (n_t, D_DIM)
    y: np.ndarray  # (T,) indice de l'action choisie
    action_ids: list[str]
    expression: str
    ast: dict[str, Any] | None
    ast_key: str
    ast_depth: int
    sql: str | None
    split: str = "train"

    @property
    def steps(self) -> int:
        return len(self.y)


@dataclass
class TraceSet:
    traces: list[Trace] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)

    def by_split(self, split: str) -> list[Trace]:
        return [t for t in self.traces if t.split == split]

    def stats(self) -> dict[str, Any]:
        splits: dict[str, dict[str, Any]] = {}
        for t in self.traces:
            s = splits.setdefault(t.split, {"traces": 0, "steps": 0, "max_ast_depth": 0, "schemas": set()})
            s["traces"] += 1
            s["steps"] += t.steps
            s["max_ast_depth"] = max(s["max_ast_depth"], t.ast_depth)
            s["schemas"].add(t.schema)
        for s in splits.values():
            s["schemas"] = sorted(s["schemas"])
        return {"splits": splits, "skipped": len(self.skipped), "traces": len(self.traces),
                "steps": sum(t.steps for t in self.traces),
                "mean_candidates": round(float(np.mean([len(c) for t in self.traces for c in t.cands]) or 0), 2)
                if self.traces else 0}


def schema_values(schema: Schema) -> dict[str, list[Any]]:
    """Valeurs connues par colonne (exemples du schéma), pour lier « Bordeaux » à `Customers.city`."""
    return {f"{e.name}.{a.name}": list(a.examples) for e in schema.entities for a in e.attributes if a.examples}


class TraceBuilder:
    """Construit des `Trace` : NLP -> dérivation enseignante -> encodage numérique."""

    def __init__(self, grammar_text: str | None = None, encoder: QuestionEncoder | None = None,
                 max_depth: int = 14, max_nodes: int = 300, pipeline: NLPPipeline | None = None):
        self.grammar = compile_grammar(grammar_text or DEFAULT_GRAMMAR.read_text(encoding="utf-8"))
        if not self.grammar.ok:
            raise ValueError("grammaire invalide : " + "; ".join(d.message for d in self.grammar.diagnostics[:3]))
        self.encoder = encoder
        self.max_depth, self.max_nodes = max_depth, max_nodes
        self.pipeline = pipeline or NLPPipeline()

    def analyze(self, question: str, schema: Schema, config: NLPConfig | None = None) -> dict[str, Any]:
        return self.pipeline.analyze(question, config or NLPConfig(), schema, schema_values(schema)).context

    def derive(self, schema: Schema, context: dict[str, Any], model_factory: Callable[[int], Any], seed: int = 1,
               max_backtracks: int = 200):
        cfg = GenerationConfig(count=1, seed=seed, max_depth=self.max_depth, max_nodes=self.max_nodes,
                               max_backtracks=max_backtracks)
        ctx = Context({"schema": schema, "input": context})
        return generate(self.grammar, cfg, model_factory=model_factory, context=ctx)[0], ctx

    def build(self, question: str, schema: Schema, template: str = "", deep: bool = False, split: str = "train",
              compile_fn: Callable[[dict[str, Any], Schema], dict[str, Any]] | None = None) -> Trace:
        context = self.analyze(question, schema)
        gen, ctx = self.derive(schema, context, lambda s: HeuristicDecisionModel(context, seed=s, greedy=True))
        sql = None
        if compile_fn is not None:
            out = compile_fn(gen.ast, schema)
            if not out.get("ok"):
                raise ValueError(f"AST non compilable : {out.get('error')}")
            sql = out.get("inlined") or out.get("text")
        state = replay(self.grammar, gen.action_ids, self.max_depth, self.max_nodes, context=ctx)
        feat = Featurizer(context, self.encoder)
        rows, cands, ys = [], [], []
        prev = np.zeros(D_DIM, dtype=np.float32)
        for k, step in enumerate(gen.trajectory):
            rows.append(np.concatenate([feat.step_vector(state, step.selected, k), prev]))
            cands.append(np.stack([feat.action_vector(state, a) for a in step.available]))
            ys.append(step.selected_index)
            prev = feat.action_vector(state, step.selected)
        return Trace(question=question, schema=schema.name, template=template, deep=deep, context=context, z=feat.z,
                     X=np.stack(rows), cands=cands, y=np.array(ys, dtype=np.int64), action_ids=gen.action_ids,
                     expression=gen.expression, ast=gen.ast, ast_key=ast_key(gen.ast), ast_depth=ast_depth(gen.ast),
                     sql=sql, split=split)

    def build_many(self, items: Sequence[tuple[str, str, bool]], schema: Schema, split: str,
                   compile_fn: Callable[[dict[str, Any], Schema], dict[str, Any]] | None = None,
                   into: TraceSet | None = None) -> TraceSet:
        out = into or TraceSet()
        for text, template, deep in items:
            try:
                out.traces.append(self.build(text, schema, template, deep, split, compile_fn))
            except Exception as e:  # noqa: BLE001 - question non dérivable : consignée, jamais inventée
                out.skipped.append({"question": text, "schema": schema.name, "error": f"{type(e).__name__}: {str(e)[:100]}"})
        return out
