"""Trajectoires de décision de référence pour un dataset dont on ne connaît que le SQL gold.

Le gold SQL n'est pas converti en une trajectoire unique : plusieurs programmes (ordre des conjonctions, sens des
jointures, `COUNT(*)` / `COUNT(pk)`, `DISTINCT` superflu…) sont équivalents. On explore donc toutes les dérivations que
la grammaire autorise pour la question analysée (`oracle.search`) et on accepte une feuille si **son SQL compilé a la
même dénotation que le gold sur la base** (multiensemble ; ordre pris en compte si le gold trie), le critère de
l'Execution Accuracy officielle.

Résultat par exemple :
- `reachable`   : au moins une dérivation atteint le gold -> la décision est la seule cause possible d'un échec ;
- `unreachable` : aucune dérivation n'y parvient -> limite de la grammaire, de l'analyse ou de la liaison au schéma ;
- `budget`      : exploration incomplète (trop de dérivations) -> non mesurable, jamais deviné.

Comparaison avec la trajectoire d'un moteur : `Transition Accuracy` = part des décisions (à au moins deux options) où
l'action choisie appartient à l'ensemble des actions correctes, tant que la trajectoire reste sur une branche correcte ;
`first_divergence` = première décision hors de cet ensemble, avec les actions qui auraient été correctes.

Limite : l'égalité de dénotation sur une seule base peut accepter un programme faux mais coïncident (comme l'EX
officielle) ; elle est plus stricte avec les bases du test suite.
"""
from __future__ import annotations

import re
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from ..compilers.sql import SQLCompiler
from ..core.decision.oracle import BudgetExceeded, OracleResult, search
from ..core.nodes import normalize_ast
from ..core.providers.registry import Context
from ..core.transition import State, TransitionEngine


def _denotation(db: Path, sql: str, params: Any = None, limit: int = 20000) -> list[tuple] | None:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode(errors="replace")
    try:
        cur = con.execute(sql, params or {})
        return cur.fetchmany(limit)
    except Exception:  # noqa: BLE001
        return None
    finally:
        con.close()


def _norm(rows: list[tuple]) -> list[tuple]:
    def v(x: Any) -> Any:
        return round(x, 6) if isinstance(x, float) else x
    return [tuple(v(x) for x in r) for r in rows]


_DISTINCT = re.compile(r"\bdistinct\b", re.I)


def execution_goal(gold_sql: str, db: Path, schema: Any) -> Callable[[State], bool]:
    """Comme l'EX officielle (`keep_distinct=False`) : DISTINCT est retiré des deux requêtes avant comparaison."""
    gold = _denotation(db, _DISTINCT.sub(" ", gold_sql))
    ordered = "order by" in gold_sql.lower()
    if gold is None:
        raise ValueError("le SQL gold ne s'exécute pas")
    gold_n = _norm(gold)
    gold_bag = Counter(gold_n)
    compiler = SQLCompiler()

    def accept(state: State) -> bool:
        ast = normalize_ast(state.grammar.grammar, state.tree())
        q = compiler.compile(ast, schema)
        rows = _denotation(db, _DISTINCT.sub(" ", q.text), q.params)
        if rows is None or len(rows) != len(gold):
            return False
        rows_n = _norm(rows)
        if ordered:
            return rows_n == gold_n
        return Counter(rows_n) == gold_bag

    return accept


def reference(analysis_ctx: dict[str, Any], schema: Any, database: Any, grammar: Any, gold_sql: str, db: Path,
              max_depth: int, max_nodes: int, budget: int) -> tuple[str, OracleResult | None]:
    sources: dict[str, Any] = {"schema": schema, "input": analysis_ctx}
    if database is not None:
        sources["database"] = database
    engine = TransitionEngine(Context(sources, limit=200), max_depth, max_nodes)
    try:
        res = search(engine, grammar, execution_goal(gold_sql, db, schema), budget)
    except BudgetExceeded:
        return "budget", None
    except ValueError:
        return "gold_error", None
    return ("reachable" if res.found else "unreachable"), res


def compare(trajectory: list[str], res: OracleResult) -> dict[str, Any]:
    """Transition Accuracy et première divergence d'une trajectoire (identifiants d'actions) par rapport à l'oracle."""
    key: tuple[str, ...] = ()
    decisions = correct = 0
    divergence = None
    for i, aid in enumerate(trajectory):
        step = res.steps.get(key)
        if step is None:
            break
        good = {step.actions[g].id for g in step.good}
        if len(step.actions) > 1:
            decisions += 1
            if aid in good:
                correct += 1
        if aid not in good:
            divergence = {"step": i, "chosen": aid,
                          "chosen_label": next((a.label for a in step.actions if a.id == aid), aid),
                          "good": [{"id": step.actions[g].id, "label": step.actions[g].label} for g in step.good][:8],
                          "options": len(step.actions)}
            break
        key = key + (aid,)
    return {"decisions": decisions, "correct": correct,
            "accuracy": round(correct / decisions, 4) if decisions else None, "divergence": divergence,
            "reference_path": res.path()}
