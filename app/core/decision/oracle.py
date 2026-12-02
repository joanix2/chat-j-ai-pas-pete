"""Oracle de dérivation : étiquettes d'entraînement tirées de la **réponse attendue**, sans aucun modèle enseignant.

Pour une question dont on connaît le programme attendu (AST du corpus, ou AST construit avec une question
synthétique), on explore **toutes** les dérivations autorisées par le moteur (recherche en profondeur, budget borné).
Une feuille est acceptée si son AST, normalisé, égale l'AST attendu. Une action est **bonne** si au moins une feuille
acceptée se trouve sous elle. À chaque décision, l'étiquette est donc un *ensemble* d'actions correctes : plusieurs
ordres de conjonction ou de jointure donnent le même programme.

Si le budget est épuisé, l'exploration est incomplète : des actions correctes pourraient être marquées fausses.
L'exemple est alors écarté (jamais deviné).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from ..transition import Action, LimitsError, State, TransitionEngine, TransitionError


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class OracleStep:
    state: State
    actions: list[Action]
    good: list[int]  # indices des actions menant à au moins un programme accepté


@dataclass
class OracleResult:
    steps: dict[tuple[str, ...], OracleStep] = field(default_factory=dict)  # clé : trajectoire avant la décision
    leaves: int = 0
    accepted: int = 0

    @property
    def found(self) -> bool:
        return self.accepted > 0

    def path(self) -> list[str]:
        """Trajectoire canonique : la première bonne action à chaque décision."""
        key: tuple[str, ...] = ()
        while key in self.steps:
            s = self.steps[key]
            key = key + (s.actions[s.good[0]].id,)
        return list(key)

    def decisions(self) -> list[OracleStep]:
        """Décisions sous une branche correcte, avec au moins deux actions (les seules qui apprennent quelque chose)."""
        return [s for s in self.steps.values() if len(s.actions) > 1]


def search(engine: TransitionEngine, grammar: Any, accept: Callable[[State], bool], budget: int = 5000) -> OracleResult:
    """Explore toutes les dérivations ; lève `BudgetExceeded` au-delà de `budget` feuilles."""
    res = OracleResult()

    def rec(state: State) -> bool:
        if engine.is_terminal(state):
            res.leaves += 1
            if res.leaves > budget:
                raise BudgetExceeded(f"plus de {budget} dérivations complètes")
            try:
                ok = bool(accept(state))
            except Exception:  # noqa: BLE001 - AST non compilable : feuille refusée
                ok = False
            res.accepted += ok
            return ok
        actions = engine.available_actions(state)
        good = []
        for i, a in enumerate(actions):
            try:
                child = engine.transition(state, a)
            except (LimitsError, TransitionError):
                continue
            if rec(child):
                good.append(i)
        if good:
            res.steps[tuple(a.id for a in state.history)] = OracleStep(state, actions, good)
        return bool(good)

    rec(engine.initial_state(grammar))
    return res


# -- critères d'acceptation ---------------------------------------------------------------------------------------
def relational_goal(gold: dict[str, Any], schema: Any) -> Callable[[State], bool]:
    """Feuille acceptée si son plan relationnel, au format du corpus et normalisé, égale `gold`."""
    from ...benchmarks.evaluate import normalize_ast as corpus_norm
    from ...benchmarks.evaluate import plan_to_corpus_ast
    from ...relational import plan as P
    from ..nodes import normalize_ast

    target = corpus_norm(gold, schema)

    def accept(state: State) -> bool:
        ast = normalize_ast(state.grammar.grammar, state.tree())
        rel = P.ast_to_plan(ast)
        if P.check_structure(rel) or P.check_semantics(rel, schema):
            return False
        return corpus_norm(plan_to_corpus_ast(rel), schema) == target

    return accept


def value_goal(expected: float) -> Callable[[State], bool]:
    """Feuille arithmétique acceptée si sa valeur égale `expected`."""
    from ...compilers.arithmetic import evaluate, is_arithmetic
    from ..nodes import normalize_ast

    def accept(state: State) -> bool:
        ast = normalize_ast(state.grammar.grammar, state.tree())
        if not is_arithmetic(ast):
            return False
        v = evaluate(ast)["value"]
        return isinstance(v, (int, float)) and abs(float(v) - float(expected)) < 1e-9

    return accept


def label_question(nlp: Any, question: str, schema: Any, values: dict[str, list[Any]] | None, reference_date: Any,
                   grammar_text: str, gold: dict[str, Any] | None = None, value: float | None = None,
                   max_depth: int = 16, max_nodes: int = 200, budget: int = 5000,
                   database: Any = None) -> tuple[dict[str, Any], OracleResult]:
    """Analyse la question puis explore la grammaire : (contexte symbolique, résultat de l'oracle)."""
    from ..compiler import compile_grammar
    from ..nlp.models import NLPConfig
    from ..providers.registry import Context

    ctx = nlp.analyze(question, NLPConfig(reference_date=reference_date), schema, values).context
    sources: dict[str, Any] = {"schema": schema, "input": ctx}
    if database is not None:
        sources["database"] = database
    engine = TransitionEngine(Context(sources, limit=200), max_depth, max_nodes)
    grammar = _GRAMMARS.get(grammar_text) or _GRAMMARS.setdefault(grammar_text, compile_grammar(grammar_text).require_ok())
    accept = value_goal(value) if value is not None else relational_goal(gold or {}, schema)
    return ctx, search(engine, grammar, accept, budget)


_GRAMMARS: dict[str, Any] = {}
