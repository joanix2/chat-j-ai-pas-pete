"""Nœuds de dérivation, sérialisation en arbre et normalisation AST."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from .grammar import Grammar
from .providers.base import Candidate

NONTERMINAL = "nonterminal"
TERMINAL = "terminal"
DYNAMIC = "dynamic"


@dataclass(frozen=True, slots=True)
class Node:
    """Nœud de l'arbre de dérivation.

    `created` / `expanded` sont les numéros d'étape (0 = état initial) de création du nœud et de
    sa décision (expansion pour un non-terminal, choix du candidat pour un nœud dynamique).
    `position` est l'indice du symbole dans la production du parent (ordre de sérialisation).
    """

    id: int
    kind: str
    symbol: str
    depth: int  # distance à la racine, en arêtes
    parent: int | None
    created: int
    production: str | None = None
    children: tuple[int, ...] = ()
    expanded: int | None = None
    position: int = 0
    candidate: Candidate | None = None

    @property
    def is_pending(self) -> bool:
        if self.kind == NONTERMINAL:
            return self.production is None
        return self.kind == DYNAMIC and self.candidate is None


def build_tree(nodes: Mapping[int, Node], root: int = 0) -> dict[str, Any]:
    n = nodes[root]
    out: dict[str, Any] = {
        "id": n.id,
        "type": n.kind,
        "name": n.symbol,
        "production": n.production,
        "depth": n.depth,
        "created": n.created,
        "expanded": n.expanded,
        "children": [build_tree(nodes, c) for c in n.children],
    }
    if n.kind == DYNAMIC:
        out["candidate"] = n.candidate.to_dict() if n.candidate else None
        out["text"] = n.candidate.surface if n.candidate else None
    return out


def tree_tokens(tree: dict[str, Any], placeholders: bool = False) -> list[str]:
    """Feuilles de l'arbre, de gauche à droite (symboles silencieux omis)."""
    parts: list[str] = []
    stack = [tree]
    while stack:
        n = stack.pop()
        if n["type"] == TERMINAL:
            parts.append(n["name"])
        elif n["type"] == DYNAMIC:
            if n.get("text") is not None:
                parts.append(n["text"])
            elif placeholders:
                parts.append(f"‹@{n['name']}›")
        elif n["production"] is None:
            if placeholders:
                parts.append(f"‹{n['name']}›")
        else:
            stack.extend(reversed(n["children"]))
    return [p for p in parts if p]


def tree_yield(tree: dict[str, Any], placeholders: bool = False) -> str:
    """Expression produite (feuilles de gauche à droite, séparées par une espace)."""
    return " ".join(tree_tokens(tree, placeholders))


def tree_stats(tree: dict[str, Any]) -> tuple[int, int]:
    """(profondeur, nombre de nœuds)."""
    depth = count = 0
    stack = [tree]
    while stack:
        n = stack.pop()
        count += 1
        depth = max(depth, n["depth"])
        stack.extend(n["children"])
    return depth, count


def normalize_ast(grammar: Grammar, tree: dict[str, Any]) -> dict[str, Any] | None:
    """AST normalisé selon `-> Label`, `@collapse` et `@drop` ; None si aucune règle n'est définie."""
    if not grammar.has_ast_rules:
        return None

    def visit(n: dict[str, Any]) -> dict[str, Any] | None:
        if n["type"] == TERMINAL:
            if n["name"] in grammar.drop or not n["name"]:
                return None
            return {"id": n["id"], "type": "token", "value": n["name"], "production": None, "children": []}
        if n["type"] == DYNAMIC:
            cand = n.get("candidate") or {}
            if not n.get("text"):
                return None
            return {"id": n["id"], "type": "token", "value": n["text"], "production": None, "children": [],
                    "kind": cand.get("kind"), "datatype": cand.get("type"), "symbol": "@" + n["name"],
                    "candidate": cand}
        kids = [k for k in map(visit, n["children"]) if k is not None]
        explicit = grammar.production(n["production"]).label if n["production"] is not None else None
        if n["name"] in grammar.collapse and len(kids) == 1 and not explicit:
            return kids[0]
        label = explicit or n["name"]
        if len(kids) == 1 and kids[0]["type"] == "token":
            out = {"id": n["id"], "type": label, "value": kids[0]["value"],
                   "production": n["production"], "children": []}
            if "kind" in kids[0]:
                out["kind"], out["datatype"], out["candidate"] = kids[0]["kind"], kids[0]["datatype"], kids[0]["candidate"]
            return out
        return {"id": n["id"], "type": label, "value": None, "production": n["production"], "children": kids}

    return visit(tree)
