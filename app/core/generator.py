"""Génération procédurale d'arbres : moteur de transition + modèle de décision."""
from __future__ import annotations

import secrets
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from .compiler import CompiledGrammar
from .decision import DecisionModel, RandomDecisionModel, WeightedDecisionModel
from .nodes import normalize_ast
from .transition import Action, State, TransitionEngine
from .validation import check_derivation_tree

ModelFactory = Callable[[int], DecisionModel]  # graine de l'arbre -> modèle


@dataclass
class GenerationConfig:
    count: int = 1
    max_depth: int = 12
    max_nodes: int = 200
    seed: int | None = None
    weights: dict[str, float] = field(default_factory=dict)


@dataclass
class DecisionStep:
    """Une décision : état avant l'action, actions disponibles, action choisie, mesures après l'action."""

    step: int  # 1..n
    node_id: int
    rule: str
    pending: list[str]  # symboles restant à développer avant l'action (le premier est développé)
    available: list[Action]
    selected: Action
    selected_index: int
    node_depth: int
    depth: int
    node_count: int


@dataclass
class Generation:
    index: int
    seed: int
    start: str
    expression: str
    tree: dict[str, Any]
    ast: dict[str, Any] | None
    depth: int
    node_count: int
    trajectory: list[DecisionStep]


def unknown_weight_keys(grammar: CompiledGrammar, weights: Iterable[str]) -> list[str]:
    known = {p.id for p in grammar.grammar.productions()}
    return sorted(set(weights) - known)


def default_model_factory(weights: dict[str, float]) -> ModelFactory:
    if weights:
        return lambda seed: WeightedDecisionModel(weights, seed)
    return lambda seed: RandomDecisionModel(seed)


def run_derivation(
    engine: TransitionEngine, grammar: CompiledGrammar, model: DecisionModel
) -> tuple[State, list[DecisionStep]]:
    state = engine.initial_state(grammar)
    steps: list[DecisionStep] = []
    while not engine.is_terminal(state):
        actions = engine.available_actions(state)
        if not actions:
            raise RuntimeError("aucune action disponible dans un état non terminal")
        focus = state.focus
        assert focus is not None
        pending = state.pending_symbols()
        selected = model.select(state, actions)
        state = engine.transition(state, selected)  # lève InvalidActionError si le modèle triche
        steps.append(DecisionStep(
            step=len(steps) + 1, node_id=focus.id, rule=focus.symbol, pending=pending,
            available=actions, selected=selected, selected_index=actions.index(selected),
            node_depth=focus.depth, depth=state.depth, node_count=state.node_count,
        ))
    return state, steps


def generate(
    grammar: CompiledGrammar, config: GenerationConfig, model_factory: ModelFactory | None = None
) -> list[Generation]:
    """Génère `config.count` arbres ; l'arbre i utilise la graine `seed + i` (reproductible isolément)."""
    if config.count < 1:
        raise ValueError("count >= 1 requis")
    unknown = unknown_weight_keys(grammar, config.weights)
    if unknown:
        raise ValueError(f"pondérations pour des productions inconnues : {', '.join(unknown)}")
    factory = model_factory or default_model_factory(config.weights)
    base = config.seed if config.seed is not None else secrets.randbelow(2**31)
    engine = TransitionEngine(config.max_depth, config.max_nodes)
    out: list[Generation] = []
    for i in range(config.count):
        seed = base + i
        state, steps = run_derivation(engine, grammar, factory(seed))
        tree = state.tree()
        problems = check_derivation_tree(grammar.grammar, tree, grammar.start, config.max_depth, config.max_nodes)
        if problems:
            raise RuntimeError(f"arbre généré invalide : {problems[0]}")
        out.append(Generation(
            index=i, seed=seed, start=grammar.start or "", expression=state.expression(), tree=tree,
            ast=normalize_ast(grammar.grammar, tree), depth=state.depth, node_count=state.node_count,
            trajectory=steps,
        ))
    return out


def replay(grammar: CompiledGrammar, production_ids: Iterable[str], max_depth: int = 12,
           max_nodes: int = 200) -> State:
    """Reconstruit un état (et donc un arbre) à partir d'une trajectoire d'identifiants de productions."""
    engine = TransitionEngine(max_depth, max_nodes)
    state = engine.initial_state(grammar)
    for pid in production_ids:
        state = engine.transition(state, engine.action_by_id(state, pid))
    return state
