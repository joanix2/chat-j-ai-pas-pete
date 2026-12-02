"""Génération procédurale : moteur de transition + modèle de décision + retour arrière borné."""
from __future__ import annotations

import secrets
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

from .compiler import CompiledGrammar
from .decision import DecisionModel, RandomDecisionModel, WeightedDecisionModel
from .nodes import normalize_ast
from .providers.registry import Context
from .transition import Action, State, TransitionEngine, TransitionError
from .validation import check_derivation_tree

ModelFactory = Callable[[int], DecisionModel]  # graine de l'arbre -> modèle


class GenerationError(RuntimeError):
    """Aucune dérivation complète trouvée (impasses non résolues dans la limite de retours arrière).

    `steps` : décisions de la dernière branche explorée avant l'abandon ; `tree` : arbre partiel correspondant
    (inspection des décisions ayant échoué)."""

    def __init__(self, message: str, steps: list["DecisionStep"] | None = None, tree: dict[str, Any] | None = None,
                 blocked: dict[str, Any] | None = None):
        super().__init__(message)
        self.steps = steps or []
        self.tree = tree
        self.blocked = blocked


@dataclass
class GenerationConfig:
    count: int = 1
    max_depth: int = 12
    max_nodes: int = 200
    max_decisions: int | None = None
    seed: int | None = None
    weights: dict[str, float] = field(default_factory=dict)
    strategy: str = "dfs"
    max_backtracks: int = 200


@dataclass
class DecisionStep:
    """Une décision : nœud décidé, actions disponibles/écartées, action choisie, mesures après l'action."""

    step: int  # 1..n
    node_id: int
    rule: str  # symbole du nœud décidé (règle ou chemin de fournisseur)
    kind: str  # "production" | "candidate"
    pending: list[str]  # symboles restant à décider avant l'action
    available: list[Action]
    forbidden: list[tuple[Action, str]]
    selected: Action
    selected_index: int
    node_depth: int
    depth: int
    node_count: int
    bindings: dict[str, Any]
    probabilities: list[float] | None = None  # distribution du modèle sur `available` (si fournie)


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
    backtracks: int = 0

    @property
    def action_ids(self) -> list[str]:
        return [s.selected.id for s in self.trajectory]


def unknown_weight_keys(grammar: CompiledGrammar, weights: Iterable[str]) -> list[str]:
    """Clés de pondération qui ne désignent ni une production, ni un candidat (`kind:`/`type:name`)."""
    known = {p.id for p in grammar.grammar.productions()}
    return sorted(k for k in set(weights) if k not in known and ":" not in k)


def default_model_factory(weights: dict[str, float]) -> ModelFactory:
    if weights:
        return lambda seed: WeightedDecisionModel(weights, seed)
    return lambda seed: RandomDecisionModel(seed)


@dataclass
class _Frame:
    state: State
    actions: list[Action]
    forbidden: list[tuple[Action, str]]
    excluded: set[str] = field(default_factory=set)
    selected: Action | None = None
    probabilities: list[float] | None = None


def run_derivation(
    engine: TransitionEngine, grammar: CompiledGrammar, model: DecisionModel, max_backtracks: int = 200,
    record_probabilities: bool = True,
) -> tuple[State, list[DecisionStep], int]:
    """Dérive un arbre complet. Une impasse (symbole dynamique sans candidat admissible) provoque un
    retour arrière borné : l'action menant à l'impasse est écartée puis une autre est tirée.

    Retourne (état final, trajectoire, nombre de retours arrière).
    """
    state = engine.initial_state(grammar)
    frames: list[_Frame] = []
    backtracks = 0
    while not engine.is_terminal(state):
        frames.append(_Frame(state, *engine.available_actions_and_forbidden(state)))
        while True:
            frame = frames[-1]
            remaining = [a for a in frame.actions if a.id not in frame.excluded]
            if remaining:
                break
            if not frame.actions:
                # Impasse franche : saut arrière vers l'expansion du parent du nœud bloqué (un choix de
                # production antérieur a rendu le fournisseur insatisfiable), avant le retour chronologique.
                focus = engine.focus(frame.state)
                blamed = engine.blockers(frame.state, focus) if focus is not None else set()
                culprit = next((i for i in range(len(frames) - 2, -1, -1)
                                if (f := engine.focus(frames[i].state)) is not None and f.id in blamed
                                and frames[i].selected is not None), None)
                if culprit is not None:
                    backtracks += len(frames) - 1 - culprit
                    del frames[culprit + 1:]
                    frames[culprit].excluded.add(frames[culprit].selected.id)  # type: ignore[union-attr]
                    if backtracks > max_backtracks:
                        raise _failure(engine, frames, backtracks)
                    continue
                parent = focus.parent if focus is not None else None
                target = next((i for i in range(len(frames) - 2, -1, -1)
                               if (f := engine.focus(frames[i].state)) is not None and f.id == parent
                               and frames[i].selected is not None), None)
                if target is not None:
                    backtracks += len(frames) - 1 - target
                    del frames[target + 1:]
                    frames[target].excluded.add(frames[target].selected.id)  # type: ignore[union-attr]
                    if backtracks > max_backtracks:
                        raise _failure(engine, frames, backtracks)
                    continue
            frames.pop()
            backtracks += 1
            if not frames or backtracks > max_backtracks:
                raise _failure(engine, frames, backtracks)
            assert frames[-1].selected is not None
            frames[-1].excluded.add(frames[-1].selected.id)
        frame.selected = model.select(frame.state, remaining)
        if record_probabilities:
            dist = model.distribution(frame.state, remaining)
            if dist is not None:  # projetée sur toutes les actions autorisées (0 pour les actions déjà écartées)
                by_id = dict(zip((a.id for a in remaining), dist))
                frame.probabilities = [round(by_id.get(a.id, 0.0), 6) for a in frame.actions]
        state = engine.transition(frame.state, frame.selected)

    return state, _steps(engine, frames, state), backtracks


def _steps(engine: TransitionEngine, frames: list[_Frame], final: State) -> list[DecisionStep]:
    steps: list[DecisionStep] = []
    for i, fr in enumerate(frames):
        focus = engine.focus(fr.state)
        if focus is None or fr.selected is None:
            break
        after = frames[i + 1].state if i + 1 < len(frames) else final
        scope = fr.state.scopes.get(focus.parent, {}) if focus.parent is not None else {}
        steps.append(DecisionStep(
            step=i + 1, node_id=focus.id, rule=focus.symbol, kind=fr.selected.kind,
            pending=fr.state.pending_symbols(), available=fr.actions, forbidden=fr.forbidden,
            selected=fr.selected, selected_index=fr.actions.index(fr.selected), node_depth=focus.depth,
            depth=after.depth, node_count=after.node_count,
            bindings={k: getattr(v, "id", v) for k, v in scope.items()}, probabilities=fr.probabilities,
        ))
    return steps


def _failure(engine: TransitionEngine, frames: list[_Frame], backtracks: int) -> GenerationError:
    """Erreur d'impasse avec la branche la plus récente (décisions prises) et le nœud bloqué."""
    last = frames[-1] if frames else None
    blocked = None
    if last is not None:
        focus = engine.focus(last.state)
        blocked = {"node": None if focus is None else {"id": focus.id, "symbol": focus.symbol, "kind": focus.kind},
                   "forbidden": [{"id": a.id, "label": a.label, "reason": r} for a, r in last.forbidden[:20]]}
    tree = last.state.tree() if last is not None else None
    return GenerationError(f"impasse de dérivation ({backtracks} retour(s) arrière)",
                           _steps(engine, frames, last.state) if last else [], tree, blocked)


def generate(
    grammar: CompiledGrammar, config: GenerationConfig, model_factory: ModelFactory | None = None,
    context: Context | None = None,
) -> list[Generation]:
    """Génère `config.count` arbres ; l'arbre i utilise la graine `seed + i` (reproductible isolément)."""
    if config.count < 1:
        raise ValueError("count >= 1 requis")
    unknown = unknown_weight_keys(grammar, config.weights)
    if unknown:
        raise ValueError(f"pondérations pour des clés inconnues : {', '.join(unknown)}")
    factory = model_factory or default_model_factory(config.weights)
    base = config.seed if config.seed is not None else secrets.randbelow(2**31)
    engine = TransitionEngine(context, config.max_depth, config.max_nodes, config.max_decisions, config.strategy)
    out: list[Generation] = []
    for i in range(config.count):
        seed = base + i
        state, steps, backtracks = run_derivation(engine, grammar, factory(seed), config.max_backtracks)
        tree = state.tree()
        problems = check_derivation_tree(grammar.grammar, tree, grammar.start, config.max_depth, config.max_nodes)
        if problems:
            raise RuntimeError(f"arbre généré invalide : {problems[0]}")
        out.append(Generation(
            index=i, seed=seed, start=grammar.start or "", expression=state.expression(), tree=tree,
            ast=normalize_ast(grammar.grammar, tree), depth=state.depth, node_count=state.node_count,
            trajectory=steps, backtracks=backtracks,
        ))
    return out


def replay(grammar: CompiledGrammar, action_ids: Iterable[str], max_depth: int = 12, max_nodes: int = 200,
           context: Context | None = None, max_decisions: int | None = None, strategy: str = "dfs") -> State:
    """Reconstruit un état à partir d'une suite d'identifiants d'actions (productions et candidats)."""
    engine = TransitionEngine(context, max_depth, max_nodes, max_decisions, strategy)
    state = engine.initial_state(grammar)
    for aid in action_ids:
        state = engine.transition(state, engine.action_by_id(state, aid))
    return state


def export_trajectory(engine: TransitionEngine, grammar: CompiledGrammar, action_ids: Sequence[str]) -> dict[str, Any]:
    """Trajectoire complète au format compact sans duplication.

    `states[i]` est l'état avant l'étape i+1 (donc `next_state` de l'étape i = `state` de l'étape i+1) ;
    chaque étape référence ses états par indice.
    """
    state = engine.initial_state(grammar)
    states = [engine.describe(state)]
    steps = []
    for i, aid in enumerate(action_ids):
        focus = engine.focus(state)
        allowed, forbidden = engine.available_actions_and_forbidden(state)
        chosen = next((a for a in allowed if a.id == aid), None)
        if chosen is None or focus is None:
            raise TransitionError(f"étape {i + 1} : action « {aid} » indisponible")
        desc = states[-1]
        steps.append({
            "step": i + 1, "state": i, "next_state": i + 1,
            "context": {"focus": desc["focus"], "bindings": desc["bindings"], "constraints": desc["constraints"],
                        "candidate_limit": engine.context.limit,
                        "forbidden": [{"id": a.id, "reason": r} for a, r in forbidden[:50]]},
            "available_actions": [a.to_dict() for a in allowed],
            "selected_action": chosen.id,
        })
        state = engine.transition(state, chosen)
        states.append(engine.describe(state))
    return {"states": states, "steps": steps}
