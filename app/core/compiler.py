"""Compilation du texte BNF en grammaire analysée, et vue graphe de la grammaire."""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

from .grammar import Diagnostic, Grammar, GrammarError
from .parser import parse_grammar
from .validation import GrammarAnalysis, validate


@dataclass
class CompiledGrammar:
    """Grammaire analysée. Présente même en cas d'erreurs afin d'afficher le graphe et les diagnostics."""

    grammar: Grammar
    analysis: GrammarAnalysis
    start: str | None
    grammar_id: str
    diagnostics: list[Diagnostic]
    registry: Any = None

    @property
    def ok(self) -> bool:
        return not any(d.severity == "error" for d in self.diagnostics)

    def require_ok(self) -> "CompiledGrammar":
        if not self.ok:
            raise GrammarError(self.diagnostics)
        return self


def grammar_id_of(text: str) -> str:
    normalized = "\n".join(line.rstrip() for line in text.strip().splitlines())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:12]


def compile_grammar(text: str, start: str | None = None, registry: Any = None) -> CompiledGrammar:
    parsed = parse_grammar(text)
    grammar = parsed.grammar
    if registry is None:
        from .providers.registry import default_registry
        registry = default_registry()
    chosen = start or grammar.start or next(iter(grammar.rules), None)
    analysis = GrammarAnalysis(grammar, chosen)
    diagnostics = parsed.diagnostics + validate(grammar, chosen, analysis, registry)
    if chosen in grammar.rules and grammar.rule_params(chosen):
        diagnostics.append(Diagnostic("error", "START_PARAMS", f"Le symbole initial « {chosen} » ne doit pas avoir de paramètres",
                                      grammar.rule_lines.get(chosen), None, chosen))
    return CompiledGrammar(grammar, analysis, chosen, grammar_id_of(text), diagnostics, registry)


def _finite(x: float) -> int | None:
    return None if math.isinf(x) else int(x)


def rule_summaries(c: CompiledGrammar) -> list[dict[str, Any]]:
    a = c.analysis
    return [
        {
            "name": name,
            "productions": [
                {"id": p.id, "index": p.index, "text": p.text, "label": p.label,
                 "recursive": any(s.is_rule and (s.value == name or name in a.reach.get(s.value, ()))
                                  for s in p.symbols)}
                for p in prods
            ],
            "productive": name in a.productive,
            "reachable": name in a.reachable,
            "recursive": name in a.recursive_rules,
            "min_depth": _finite(a.min_depth[name]),
            "min_nodes": _finite(a.min_nodes[name]),
            "min_decisions": _finite(a.min_decisions[name]),
            "params": [str(x) for x in c.grammar.rule_params(name)],
        }
        for name, prods in c.grammar.rules.items()
    ]


def build_graph(c: CompiledGrammar) -> dict[str, Any]:
    """Graphe statique des dépendances : non-terminal -> production -> symboles (arêtes ordonnées)."""
    a, g = c.analysis, c.grammar
    nodes: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []

    def nt_node(name: str) -> str:
        nid = f"nt:{name}"
        if nid not in nodes:
            defined = name in g.rules
            nodes[nid] = {
                "id": nid, "kind": "nonterminal", "label": name, "rule": name,
                "start": name == c.start, "undefined": not defined,
                "recursive": name in a.recursive_rules,
                "productive": name in a.productive, "reachable": name in a.reachable,
                "min_depth": _finite(a.min_depth.get(name, math.inf)),
                "min_nodes": _finite(a.min_nodes.get(name, math.inf)),
            }
        return nid

    for rule, prods in g.rules.items():
        src = nt_node(rule)
        for p in prods:
            pid = f"prod:{p.id}"
            rec_edges = [s.value for s in p.symbols
                         if s.is_rule and (s.value == rule or rule in a.reach.get(s.value, ()))]
            nodes[pid] = {
                "id": pid, "kind": "production", "label": str(p.index + 1), "rule": rule,
                "index": p.index, "production_id": p.id, "text": p.text, "ast_label": p.label,
                "empty": not p.symbols, "recursive": bool(rec_edges),
            }
            edges.append({"id": f"alt:{p.id}", "source": src, "target": pid, "kind": "alternative",
                          "order": p.index + 1, "recursive": bool(rec_edges)})
            for pos, s in enumerate(p.symbols, start=1):
                if s.terminal:
                    tid = f"t:{s.value}"
                    nodes.setdefault(tid, {"id": tid, "kind": "terminal", "label": str(s), "text": s.value})
                    recursive = False
                elif s.provider:
                    tid = f"d:{s.value}"
                    nodes.setdefault(tid, {"id": tid, "kind": "dynamic", "label": "@" + s.value,
                                           "text": s.value})
                    recursive = False
                else:
                    tid = nt_node(s.value)
                    recursive = s.value in rec_edges
                edges.append({"id": f"seq:{p.id}:{pos}", "source": pid, "target": tid, "kind": "sequence",
                              "order": pos, "recursive": recursive, "detail": str(s) if not s.terminal else None,
                              "decision": a.orders[p.id].index(pos - 1) + 1 if p.id in a.orders else pos})
    return {"nodes": list(nodes.values()), "edges": edges}
