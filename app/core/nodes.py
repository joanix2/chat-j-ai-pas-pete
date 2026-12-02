"""Nœuds de dérivation, sérialisation en arbre et normalisation AST."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from .grammar import Grammar

NONTERMINAL = "nonterminal"
TERMINAL = "terminal"


@dataclass(frozen=True, slots=True)
class Node:
    """Nœud de l'arbre de dérivation.

    `created` / `expanded` sont les numéros d'étape (0 = état initial) de création du
    nœud et de son expansion ; ils permettent de rejouer la construction.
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

    @property
    def is_pending(self) -> bool:
        return self.kind == NONTERMINAL and self.production is None


def build_tree(nodes: Mapping[int, Node], root: int = 0) -> dict[str, Any]:
    n = nodes[root]
    return {
        "id": n.id,
        "type": n.kind,
        "name": n.symbol,
        "production": n.production,
        "depth": n.depth,
        "created": n.created,
        "expanded": n.expanded,
        "children": [build_tree(nodes, c) for c in n.children],
    }


def tree_yield(tree: dict[str, Any], placeholders: bool = False) -> str:
    """Expression produite (terminaux de gauche à droite, séparés par une espace)."""
    parts: list[str] = []
    stack = [tree]
    while stack:
        n = stack.pop()
        if n["type"] == TERMINAL:
            parts.append(n["name"])
        elif n["production"] is None:
            if placeholders:
                parts.append(f"‹{n['name']}›")
        else:
            stack.extend(reversed(n["children"]))
    return " ".join(p for p in parts if p)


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
        kids = [k for k in map(visit, n["children"]) if k is not None]
        if n["name"] in grammar.collapse and len(kids) == 1:
            return kids[0]
        label = n["name"]
        if n["production"] is not None:
            label = grammar.production(n["production"]).label or label
        if len(kids) == 1 and kids[0]["type"] == "token":
            return {"id": n["id"], "type": label, "value": kids[0]["value"],
                    "production": n["production"], "children": []}
        return {"id": n["id"], "type": label, "value": None, "production": n["production"], "children": kids}

    return visit(tree)
