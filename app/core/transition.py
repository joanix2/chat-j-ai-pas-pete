"""Moteur de transition générique : dérivation gauche pas à pas, indépendant du SQL et de l'UI.

Une action développe le non-terminal le plus à gauche en attente avec l'une de ses productions.
Les actions « infeasibles » (qui rendraient impossible la complétion de l'arbre sous les limites
de profondeur et de nœuds) sont masquées : toute dérivation lancée aboutit donc à un arbre complet.

Point d'extension : `available_actions` est le seul endroit où des masques dynamiques
(contraintes contextuelles, schéma de base de données, ...) devront s'ajouter.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping

from .compiler import CompiledGrammar
from .grammar import Production
from .nodes import NONTERMINAL, TERMINAL, Node, build_tree, tree_yield


class TransitionError(ValueError):
    pass


class InvalidActionError(TransitionError):
    """Transition interdite dans l'état courant."""


class LimitsError(TransitionError):
    """Les limites sont incompatibles avec la grammaire."""


@dataclass(frozen=True)
class Action:
    node_id: int  # nœud développé
    production_id: str
    rule: str
    index: int
    text: str


@dataclass(frozen=True, eq=False)
class State:
    grammar: CompiledGrammar
    max_depth: int
    max_nodes: int
    nodes: Mapping[int, Node]
    pending: tuple[int, ...]  # nœuds restant à développer, le plus à gauche en premier
    trajectory: tuple[Action, ...]
    depth: int

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    @property
    def focus(self) -> Node | None:
        return self.nodes[self.pending[0]] if self.pending else None

    def pending_symbols(self) -> list[str]:
        return [self.nodes[i].symbol for i in self.pending]

    def tree(self) -> dict[str, Any]:
        return build_tree(self.nodes)

    def expression(self, partial: bool = False) -> str:
        return tree_yield(self.tree(), placeholders=partial)


class TransitionEngine:
    def __init__(self, max_depth: int = 12, max_nodes: int = 200):
        if max_depth < 0 or max_nodes < 1:
            raise ValueError("max_depth >= 0 et max_nodes >= 1 requis")
        self.max_depth = max_depth
        self.max_nodes = max_nodes

    def initial_state(self, grammar: CompiledGrammar) -> State:
        grammar.require_ok()
        start = grammar.start
        assert start is not None
        a = grammar.analysis
        need_depth = a.min_depth[start]
        if need_depth > self.max_depth:
            raise LimitsError(f"profondeur maximale {self.max_depth} < profondeur minimale {need_depth}")
        need_nodes = a.min_nodes_table(self.max_depth)[start][self.max_depth]
        if need_nodes > self.max_nodes:
            raise LimitsError(f"{self.max_nodes} nœuds maximum < {int(need_nodes)} nœuds minimum "
                              f"(avec une profondeur <= {self.max_depth})")
        root = Node(0, NONTERMINAL, start, 0, None, created=0)
        return State(grammar, self.max_depth, self.max_nodes, {0: root}, (0,), (), 0)

    def is_terminal(self, state: State) -> bool:
        return not state.pending

    def available_actions(self, state: State) -> list[Action]:
        focus = state.focus
        if focus is None:
            return []
        reserve = self._pending_reserve(state)
        return [self._action(focus, p) for p in state.grammar.grammar.rules[focus.symbol]
                if self._feasible(state, focus, p, reserve)]

    def transition(self, state: State, action: Action) -> State:
        focus = state.focus
        if focus is None:
            raise InvalidActionError("état terminal : aucune action applicable")
        if action.node_id != focus.id:
            raise InvalidActionError(f"le nœud à développer est {focus.id}, pas {action.node_id}")
        try:
            prod = state.grammar.grammar.production(action.production_id)
        except KeyError as e:
            raise InvalidActionError(str(e)) from None
        if prod.rule != focus.symbol:
            raise InvalidActionError(f"{prod.id} ne développe pas « {focus.symbol} »")
        if not self._feasible(state, focus, prod, self._pending_reserve(state)):
            raise InvalidActionError(f"{prod.id} interdite : l'arbre ne pourrait plus être complété "
                                     f"dans les limites (profondeur {state.max_depth}, nœuds {state.max_nodes})")
        return self._apply(state, focus, prod, action)

    def action_by_id(self, state: State, production_id: str) -> Action:
        for a in self.available_actions(state):
            if a.production_id == production_id:
                return a
        raise InvalidActionError(f"production « {production_id} » non disponible dans cet état")

    # -- interne -----------------------------------------------------------
    @staticmethod
    def _action(focus: Node, p: Production) -> Action:
        return Action(focus.id, p.id, p.rule, p.index, p.text)

    @staticmethod
    def _reserve_cost(state: State, symbol: str, depth: int) -> float:
        """Nœuds supplémentaires minimaux pour terminer `symbol` (déjà compté) placé à `depth`."""
        return state.grammar.analysis.min_nodes_table(state.max_depth)[symbol][state.max_depth - depth] - 1

    def _pending_reserve(self, state: State) -> float:
        return sum(self._reserve_cost(state, n.symbol, n.depth)
                   for n in (state.nodes[i] for i in state.pending[1:]))

    def _feasible(self, state: State, focus: Node, p: Production, reserve: float) -> bool:
        total = state.node_count + len(p.symbols) + reserve
        child_depth = focus.depth + 1
        if p.symbols and child_depth > state.max_depth:
            return False
        for s in p.symbols:
            if not s.terminal:
                total += self._reserve_cost(state, s.value, child_depth)
        return total <= state.max_nodes

    def _apply(self, state: State, focus: Node, prod: Production, action: Action) -> State:
        step = len(state.trajectory) + 1
        nodes = dict(state.nodes)
        child_ids: list[int] = []
        new_pending: list[int] = []
        for s in prod.symbols:
            nid = len(nodes)
            kind = TERMINAL if s.terminal else NONTERMINAL
            nodes[nid] = Node(nid, kind, s.value, focus.depth + 1, focus.id, created=step)
            child_ids.append(nid)
            if not s.terminal:
                new_pending.append(nid)
        nodes[focus.id] = replace(focus, production=prod.id, children=tuple(child_ids), expanded=step)
        depth = max(state.depth, focus.depth + 1) if child_ids else state.depth
        return State(state.grammar, state.max_depth, state.max_nodes, nodes,
                     tuple(new_pending) + state.pending[1:], state.trajectory + (action,), depth)
