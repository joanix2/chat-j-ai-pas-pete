"""Moteur de transition symbolique générique : dérivation guidée par décisions, déterministe.

Un état contient la grammaire, le contexte (sources externes), les nœuds de l'arbre, les nœuds en
attente de décision (`pending`), les liaisons de variables (`scopes`), l'historique des actions,
les budgets et la profondeur courante.

Deux types de décision :
- `production` : choisir la production qui développe un non-terminal ;
- `candidate`  : choisir le candidat d'un symbole dynamique (fournisseur), filtré par les
  contraintes `where`.

L'ordre de décision (qui peut différer de l'ordre de sérialisation gauche-droite) suit l'analyse des
dépendances de variables (`bindings.py`) : un producteur est décidé avant ses consommateurs.
Les actions qui rendraient impossible l'achèvement de l'arbre sous les budgets sont masquées, ainsi que
les productions qui contiennent un symbole dynamique sans candidat admissible.

Le moteur ne dépend d'aucune base de données : il n'utilise que le contrat des fournisseurs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Mapping

from .compiler import CompiledGrammar
from .constraints import CONSTRAINTS, STATEFUL
from .grammar import Arg, Production, Symbol
from .nodes import DYNAMIC, NONTERMINAL, TERMINAL, Node, build_tree, tree_yield
from .providers.base import Candidate, ProviderError
from .providers.registry import Context
from .validation import check_derivation_tree

STRATEGIES = ("dfs", "bfs")


class TransitionError(ValueError):
    pass


class InvalidActionError(TransitionError):
    """Transition interdite dans l'état courant."""


class LimitsError(TransitionError):
    """Les budgets sont incompatibles avec la grammaire."""


class _NotReady(Exception):
    pass


@dataclass(frozen=True)
class Budget:
    max_depth: int = 12
    max_nodes: int = 200
    max_decisions: int | None = None

    def __post_init__(self) -> None:
        if self.max_depth < 0 or self.max_nodes < 1 or (self.max_decisions is not None and self.max_decisions < 1):
            raise ValueError("budgets invalides (max_depth >= 0, max_nodes >= 1, max_decisions >= 1)")

    def to_dict(self) -> dict[str, Any]:
        return {"max_depth": self.max_depth, "max_nodes": self.max_nodes, "max_decisions": self.max_decisions}


@dataclass(frozen=True)
class Action:
    """Décision applicable : identifiant stable (`production_id` ou `candidate.id`) + nœud ciblé."""

    id: str
    kind: str  # "production" | "candidate"
    node_id: int
    label: str
    production_id: str | None = None
    candidate: Candidate | None = None
    rule: str | None = None
    index: int | None = None

    @property
    def text(self) -> str:
        return self.label

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"id": self.id, "kind": self.kind, "node_id": self.node_id, "label": self.label}
        if self.kind == "production":
            out.update(production_id=self.production_id, rule=self.rule, index=self.index)
        elif self.candidate is not None:
            out["candidate"] = self.candidate.to_dict()
        return out


@dataclass(frozen=True, eq=False)
class State:
    grammar: CompiledGrammar
    budget: Budget
    context: Context
    strategy: str
    nodes: Mapping[int, Node]
    pending: tuple[int, ...]  # nœuds à décider, le prochain candidat en premier
    scopes: Mapping[int, Mapping[str, Any]]  # liaisons de variables par nœud de règle développé
    history: tuple[Action, ...]
    depth: int

    @property
    def max_depth(self) -> int:
        return self.budget.max_depth

    @property
    def max_nodes(self) -> int:
        return self.budget.max_nodes

    @property
    def trajectory(self) -> tuple[Action, ...]:
        return self.history

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    @property
    def decisions(self) -> int:
        return len(self.history)

    def pending_symbols(self) -> list[str]:
        return [self.nodes[i].symbol for i in self.pending]

    def tree(self) -> dict[str, Any]:
        return build_tree(self.nodes)

    def expression(self, partial: bool = False) -> str:
        return tree_yield(self.tree(), placeholders=partial)


def _summ(value: Any) -> Any:
    return {"id": value.id, "name": value.name, "type": value.type} if isinstance(value, Candidate) else value


class TransitionEngine:
    def __init__(self, context: Context | None = None, max_depth: int = 12, max_nodes: int = 200,
                 max_decisions: int | None = None, strategy: str = "dfs"):
        if strategy not in STRATEGIES:
            raise ValueError(f"stratégie inconnue « {strategy} » (attendu : {', '.join(STRATEGIES)})")
        self.budget = Budget(max_depth, max_nodes, max_decisions)
        self.context = context or Context()
        self.strategy = strategy

    @property
    def max_depth(self) -> int:
        return self.budget.max_depth

    @property
    def max_nodes(self) -> int:
        return self.budget.max_nodes

    # -- API publique ------------------------------------------------------
    def initial_state(self, grammar: CompiledGrammar) -> State:
        grammar.require_ok()
        start = grammar.start
        assert start is not None
        a, b = grammar.analysis, self.budget
        if a.min_depth[start] > b.max_depth:
            raise LimitsError(f"profondeur maximale {b.max_depth} < profondeur minimale {a.min_depth[start]}")
        need_nodes = a.min_nodes_table(b.max_depth)[start][b.max_depth]
        if need_nodes > b.max_nodes:
            raise LimitsError(f"{b.max_nodes} nœuds maximum < {int(need_nodes)} nœuds minimum "
                              f"(avec une profondeur <= {b.max_depth})")
        if b.max_decisions is not None and a.min_decisions[start] > b.max_decisions:
            raise LimitsError(f"{b.max_decisions} décisions maximum < {int(a.min_decisions[start])} minimum")
        root = Node(0, NONTERMINAL, start, 0, None, created=0)
        return State(grammar, b, self.context, self.strategy, {0: root}, (0,), {}, (), 0)

    def is_terminal(self, state: State) -> bool:
        return not state.pending

    def is_dead_end(self, state: State) -> bool:
        return bool(state.pending) and not self.available_actions(state)

    def focus(self, state: State) -> Node | None:
        for nid in state.pending:
            if self._ready(state, state.nodes[nid]):
                return state.nodes[nid]
        return None

    def available_actions(self, state: State) -> list[Action]:
        return self._actions(state)[0]

    def available_actions_and_forbidden(self, state: State) -> tuple[list[Action], list[tuple[Action, str]]]:
        return self._actions(state)

    def forbidden_actions(self, state: State) -> list[tuple[Action, str]]:
        """Actions écartées dans l'état courant, avec le motif (budget, contrainte, impasse)."""
        return self._actions(state)[1]

    def transition(self, state: State, action: Action) -> State:
        focus = self.focus(state)
        if focus is None:
            raise InvalidActionError("état terminal ou bloqué : aucune action applicable")
        if action.node_id != focus.id:
            raise InvalidActionError(f"le nœud à décider est {focus.id}, pas {action.node_id}")
        allowed, forbidden = self._actions(state)
        chosen = next((a for a in allowed if a.id == action.id and a.kind == action.kind), None)
        if chosen is None:
            reason = next((r for a, r in forbidden if a.id == action.id), "action inconnue pour ce nœud")
            raise InvalidActionError(f"action « {action.id} » interdite : {reason}")
        return self._apply(state, focus, chosen)

    def action_by_id(self, state: State, action_id: str) -> Action:
        for a in self.available_actions(state):
            if a.id == action_id:
                return a
        raise InvalidActionError(f"action « {action_id} » non disponible dans cet état")

    def validate(self, state: State) -> list[str]:
        """Cohérence de l'état : budgets, arbre, liaisons ; rejeu de l'historique ; arbre complet si terminal."""
        problems: list[str] = []
        b = state.budget
        if state.depth > b.max_depth:
            problems.append(f"profondeur {state.depth} > {b.max_depth}")
        if state.node_count > b.max_nodes:
            problems.append(f"{state.node_count} nœuds > {b.max_nodes}")
        if b.max_decisions is not None and state.decisions > b.max_decisions:
            problems.append(f"{state.decisions} décisions > {b.max_decisions}")
        undecided = {n.id for n in state.nodes.values() if n.is_pending}
        if undecided != set(state.pending):
            problems.append("les nœuds en attente ne correspondent pas aux nœuds non décidés")
        if not state.pending:
            problems += check_derivation_tree(state.grammar.grammar, state.tree(), state.grammar.start,
                                              b.max_depth, b.max_nodes)
        try:
            replayed = self.initial_state(state.grammar)
            for act in state.history:
                replayed = self.transition(replayed, act)
            if replayed.expression(True) != state.expression(True):
                problems.append("le rejeu de l'historique ne reproduit pas l'état")
        except (TransitionError, ProviderError) as e:
            problems.append(f"historique non rejouable : {e}")
        return problems

    def describe(self, state: State) -> dict[str, Any]:
        """Description compacte et JSON-sérialisable d'un état (pour les trajectoires et l'UI)."""
        focus = self.focus(state)
        bindings: dict[str, Any] = {}
        constraints: list[str] = []
        if focus is not None and focus.parent is not None:
            bindings = {k: _summ(v) for k, v in state.scopes.get(focus.parent, {}).items()}
            sym = self._symbol(state, focus)
            constraints = [str(w) for w in sym.where]
        return {
            "depth": state.depth, "nodes": state.node_count, "decisions": state.decisions,
            "focus": None if focus is None else {"id": focus.id, "symbol": focus.symbol, "kind": focus.kind,
                                                 "depth": focus.depth},
            "pending": [[state.nodes[i].id, state.nodes[i].symbol] for i in state.pending],
            "bindings": bindings, "constraints": constraints,
            "budget": state.budget.to_dict(), "terminal": not state.pending,
            "expression": state.expression(True),
        }

    def blockers(self, state: State, node: Node) -> set[int]:
        """Nœuds frères (symboles dynamiques) dont la valeur liée alimente les arguments du nœud donné."""
        if node.parent is None:
            return set()
        sym = self._symbol(state, node)
        names = {a.value for a in sym.args if a.kind != "lit"} | {a.value for w in sym.where for a in w.args
                                                                   if a.kind != "lit"}
        parent = state.nodes[node.parent]
        prod = state.grammar.grammar.production(parent.production or "")
        return {parent.children[i] for i, s in enumerate(prod.symbols)
                if s.provider and s.bind in names and i < len(parent.children)}

    # -- symboles, portées -------------------------------------------------
    @staticmethod
    def _symbol(state: State, node: Node) -> Symbol:
        assert node.parent is not None
        return state.grammar.grammar.production(state.nodes[node.parent].production or "").symbols[node.position]

    @staticmethod
    def _eval(arg: Arg, scope: Mapping[str, Any]) -> Any:
        if arg.kind == "lit":
            return arg.value
        if arg.value not in scope:
            raise _NotReady(arg.value)
        v = scope[arg.value]
        return v.attr(arg.attr) if arg.attr and isinstance(v, Candidate) else v

    def _ready(self, state: State, node: Node) -> bool:
        if node.parent is None:
            return True
        try:
            self._input_args(state, node)
        except _NotReady:
            return False
        return True

    def _input_args(self, state: State, node: Node) -> list[Any]:
        """Valeurs des arguments d'entrée du symbole du nœud, évaluées dans la portée du parent."""
        sym = self._symbol(state, node)
        scope = state.scopes.get(node.parent, {})
        if sym.provider:
            return [self._eval(a, scope) for a in sym.args] + [self._eval(a, scope) for w in sym.where for a in w.args]
        params = state.grammar.grammar.rule_params(sym.value)
        return [self._eval(a, scope) for p, a in zip(params, sym.args) if not p.out]

    def _inputs(self, state: State, node: Node) -> dict[str, Any]:
        if node.parent is None:
            return {}
        sym = self._symbol(state, node)
        scope = state.scopes.get(node.parent, {})
        params = state.grammar.grammar.rule_params(sym.value)
        return {p.name: self._eval(a, scope) for p, a in zip(params, sym.args) if not p.out}

    def _bind(self, scopes: dict[int, Mapping[str, Any]], nodes: Mapping[int, Node], state: State,
              node_id: int, var: str, value: Any) -> None:
        scopes[node_id] = {**scopes.get(node_id, {}), var: value}
        node = nodes[node_id]
        if node.parent is None:
            return
        params = state.grammar.grammar.rule_params(node.symbol)
        for idx, p in enumerate(params):
            if p.out and p.name == var:
                parent = nodes[node.parent]
                sym = state.grammar.grammar.production(parent.production or "").symbols[node.position]
                self._bind(scopes, nodes, state, parent.id, sym.args[idx].value, value)

    # -- calcul des actions ------------------------------------------------
    def _actions(self, state: State) -> tuple[list[Action], list[tuple[Action, str]]]:
        focus = self.focus(state)
        if focus is None:
            return [], []
        if focus.kind == DYNAMIC:
            return self._candidate_actions(state, focus)
        return self._production_actions(state, focus)

    def _candidate_actions(self, state: State, node: Node) -> tuple[list[Action], list[tuple[Action, str]]]:
        sym = self._symbol(state, node)
        scope = state.scopes.get(node.parent, {})
        args = [self._eval(a, scope) for a in sym.args]
        candidates = state.context.resolve(sym.value, args)
        wheres = [(w.name, [self._eval(a, scope) for a in w.args]) for w in sym.where]
        used = self._used(state)
        allowed: list[Action] = []
        forbidden: list[tuple[Action, str]] = []
        for c in candidates:
            act = Action(c.id, "candidate", node.id, c.surface, candidate=c)
            reason = next((r for name, cargs in wheres if (r := self._violation(name, c, cargs, used))), None)
            if reason:
                forbidden.append((act, reason))
            else:
                allowed.append(act)
        return allowed, forbidden

    @staticmethod
    def _used(state: State) -> frozenset[str]:
        return frozenset(k for n in state.nodes.values() if n.candidate is not None
                         for k in (n.candidate.id, f"group:{n.candidate.metadata.get('group')}"
                                   if n.candidate.metadata.get("group") else n.candidate.id))

    @staticmethod
    def _violation(name: str, candidate: Candidate, cargs: list[Any], used: frozenset[str]) -> str | None:
        fn = CONSTRAINTS[name]
        return fn(candidate, cargs, used) if name in STATEFUL else fn(candidate, cargs)  # type: ignore[call-arg]

    def _production_actions(self, state: State, node: Node) -> tuple[list[Action], list[tuple[Action, str]]]:
        reserve_n, reserve_d = self._pending_reserve(state, node)
        inputs = self._inputs(state, node)
        allowed: list[Action] = []
        forbidden: list[tuple[Action, str]] = []
        for p in state.grammar.grammar.rules[node.symbol]:
            act = Action(p.id, "production", node.id, p.text, production_id=p.id, rule=p.rule, index=p.index)
            reason = self._infeasible(state, node, p, reserve_n, reserve_d) or self._dead_provider(state, p, inputs)
            if reason:
                forbidden.append((act, reason))
            else:
                allowed.append(act)
        return allowed, forbidden

    @staticmethod
    def _reserve_cost(state: State, symbol: str, depth: int) -> float:
        """Nœuds supplémentaires minimaux pour terminer `symbol` (déjà compté) placé à `depth`."""
        if depth > state.max_depth:
            return math.inf
        return state.grammar.analysis.min_nodes_table(state.max_depth)[symbol][state.max_depth - depth] - 1

    def _pending_reserve(self, state: State, focus: Node) -> tuple[float, float]:
        """(nœuds, décisions) minimaux pour terminer les autres nœuds en attente."""
        nodes_r = dec_r = 0.0
        a = state.grammar.analysis
        for nid in state.pending:
            n = state.nodes[nid]
            if n.id == focus.id:
                continue
            if n.kind == NONTERMINAL:
                nodes_r += self._reserve_cost(state, n.symbol, n.depth)
                dec_r += a.min_decisions[n.symbol]
            else:
                dec_r += 1
        return nodes_r, dec_r

    def _infeasible(self, state: State, focus: Node, p: Production, reserve_n: float, reserve_d: float) -> str | None:
        b = state.budget
        child_depth = focus.depth + 1
        if p.symbols and child_depth > b.max_depth:
            return f"profondeur maximale {b.max_depth} atteinte"
        total = state.node_count + len(p.symbols) + reserve_n
        dec = state.decisions + 1 + reserve_d
        a = state.grammar.analysis
        for s in p.symbols:
            if s.is_rule:
                total += self._reserve_cost(state, s.value, child_depth)
                dec += a.min_decisions[s.value]
            elif s.provider:
                dec += 1
        if total > b.max_nodes:
            return f"budget de nœuds ({b.max_nodes}) insuffisant pour terminer l'arbre"
        if b.max_decisions is not None and dec > b.max_decisions:
            return f"budget de décisions ({b.max_decisions}) insuffisant pour terminer l'arbre"
        return None

    def _dead_provider(self, state: State, p: Production, inputs: Mapping[str, Any]) -> str | None:
        """Impasse détectable : aucune affectation des symboles dynamiques de la production ne satisfait leurs
        contraintes (recherche existentielle bornée ; un budget épuisé est traité comme « faisable »)."""
        syms = [s for s in p.symbols if s.provider]
        if not syms:
            return None
        budget = [400]
        ok = self._feasible(state, syms, dict(inputs), self._used(state), budget)
        return None if ok else "aucune affectation admissible des symboles dynamiques (" + ", ".join(
            "@" + s.value for s in syms) + ")"

    def _feasible(self, state: State, syms: list[Symbol], scope: Mapping[str, Any], used: frozenset[str],
                  budget: list[int]) -> bool:
        for i, s in enumerate(syms):
            try:
                args = [self._eval(a, scope) for a in s.args]
                wheres = [(w.name, [self._eval(a, scope) for a in w.args]) for w in s.where]
            except _NotReady:
                continue
            cands = [c for c in state.context.resolve(s.value, args)
                     if all(self._violation(name, c, cargs, used) is None for name, cargs in wheres)]
            if not cands:
                return False
            rest = syms[:i] + syms[i + 1:]
            if not rest:
                return True
            for c in cands:
                budget[0] -= 1
                if budget[0] < 0:
                    return True
                nxt = {**scope, s.bind: c} if s.bind else scope
                if self._feasible(state, rest, nxt, used | {c.id}, budget):
                    return True
            return False
        return True


    # -- application -------------------------------------------------------
    def _apply(self, state: State, focus: Node, action: Action) -> State:
        step = len(state.history) + 1
        nodes = dict(state.nodes)
        scopes = dict(state.scopes)
        if action.kind == "candidate":
            cand = action.candidate
            nodes[focus.id] = replace(focus, candidate=cand, expanded=step)
            sym = self._symbol(state, focus)
            if sym.bind:
                self._bind(scopes, nodes, state, focus.parent, sym.bind, cand)  # type: ignore[arg-type]
            pending = tuple(i for i in state.pending if i != focus.id)
            return replace(state, nodes=nodes, scopes=scopes, pending=pending, history=state.history + (action,))

        prod = state.grammar.grammar.production(action.production_id or "")
        scopes[focus.id] = {**scopes.get(focus.id, {}), **self._inputs(state, focus)}
        child_ids: list[int] = []
        for pos, s in enumerate(prod.symbols):
            nid = len(nodes)
            nodes[nid] = Node(nid, s.kind if not s.is_rule else NONTERMINAL, s.value, focus.depth + 1, focus.id,
                              created=step, position=pos)
            child_ids.append(nid)
        nodes[focus.id] = replace(focus, production=prod.id, children=tuple(child_ids), expanded=step)
        order = state.grammar.analysis.orders[prod.id]
        ordered = [child_ids[i] for i in order if not prod.symbols[i].terminal]
        rest = tuple(i for i in state.pending if i != focus.id)
        pending = tuple(ordered) + rest if state.strategy == "dfs" else rest + tuple(ordered)
        depth = max(state.depth, focus.depth + 1) if child_ids else state.depth
        return replace(state, nodes=nodes, scopes=scopes, pending=pending, depth=depth,
                       history=state.history + (action,))
