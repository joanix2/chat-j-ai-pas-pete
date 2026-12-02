import random

import pytest

from app.core.compiler import compile_grammar
from app.core.decision import DecisionModel, RandomDecisionModel, WeightedDecisionModel
from app.core.generator import GenerationConfig, generate, replay, run_derivation
from app.core.nodes import tree_stats, tree_yield
from app.core.transition import Action, InvalidActionError, LimitsError, TransitionEngine
from app.core.validation import check_derivation_tree


def gen(c, **kw):
    return generate(c, GenerationConfig(**kw))


def test_reproducible_with_seed(example):
    a = gen(example, count=5, seed=123)
    b = gen(example, count=5, seed=123)
    assert [g.expression for g in a] == [g.expression for g in b]
    assert [g.tree for g in a] == [g.tree for g in b]
    assert [[s.selected.production_id for s in g.trajectory] for g in a] == \
           [[s.selected.production_id for s in g.trajectory] for g in b]


def test_different_seeds_differ(sql):
    exprs = {g.expression for g in gen(sql, count=30, seed=0)}
    assert len(exprs) > 3


def test_tree_i_is_reproducible_in_isolation(sql):
    batch = gen(sql, count=4, seed=10)
    alone = gen(sql, count=1, seed=batch[2].seed)
    assert alone[0].tree == batch[2].tree


def test_generated_trees_are_complete_and_valid(example):
    for g in gen(example, count=40, seed=7):
        assert check_derivation_tree(example.grammar, g.tree, example.start, 12, 200) == []
        assert g.expression == tree_yield(g.tree)
        assert (g.depth, g.node_count) == tree_stats(g.tree)


@pytest.mark.parametrize("max_depth,max_nodes", [(1, 50), (2, 50), (3, 30), (6, 200), (10, 15), (10, 7)])
def test_limits_are_respected(recursive, max_depth, max_nodes):
    try:
        batch = gen(recursive, count=60, seed=1, max_depth=max_depth, max_nodes=max_nodes)
    except LimitsError:
        pytest.skip("limites infaisables")
    for g in batch:
        assert g.depth <= max_depth and g.node_count <= max_nodes
        assert check_derivation_tree(recursive.grammar, g.tree, "E", max_depth, max_nodes) == []


def test_limits_respected_on_examples(example):
    for g in gen(example, count=60, seed=5, max_depth=9, max_nodes=40):
        assert g.depth <= 9 and g.node_count <= 40


def test_infeasible_limits_raise(sql):
    with pytest.raises(LimitsError):
        gen(sql, max_depth=1)


def test_trajectory_content(sql):
    g = gen(sql, seed=3)[0]
    assert len(g.trajectory) == sum(1 for n in _walk(g.tree) if n["type"] == "nonterminal")
    first = g.trajectory[0]
    assert first.step == 1 and first.rule == "Query" and first.pending == ["Query"]
    assert [a.production_id for a in first.available] == ["Query#0"]
    for s in g.trajectory:
        assert s.selected in s.available and s.available[s.selected_index] == s.selected
        assert s.node_depth <= s.depth <= g.depth
    last = g.trajectory[-1]
    assert (last.depth, last.node_count) == (g.depth, g.node_count)
    counts = [s.node_count for s in g.trajectory]
    assert counts == sorted(counts)


def test_tree_reconstruction_from_trajectory(example):
    for g in gen(example, count=15, seed=2):
        ids = [s.selected.production_id for s in g.trajectory]
        state = replay(example, ids)
        assert state.tree() == g.tree and state.expression() == g.expression


def test_reconstruction_rejects_forbidden_trajectory(sql):
    with pytest.raises(InvalidActionError):
        replay(sql, ["Query#0", "Table#0"])  # Attribute est développé en premier
    with pytest.raises(InvalidActionError):
        replay(sql, ["Query#0", "Attribute#0", "Table#0", "Condition#1", "Query#0"])  # terminal


def test_weights_bias_selection(sql):
    batch = gen(sql, count=80, seed=0, weights={"Table#0": 1000.0, "Table#1": 0.001})
    assert sum("Customers" in g.expression for g in batch) >= 78


def test_zero_weight_excludes_production(sql):
    batch = gen(sql, count=60, seed=0, weights={"Table#1": 0.0})
    assert all("Orders" not in g.expression for g in batch)


def test_all_zero_weights_fall_back_to_uniform(sql):
    batch = gen(sql, count=30, seed=0, weights={"Table#0": 0.0, "Table#1": 0.0})
    assert {"Customers" in g.expression for g in batch} == {True, False}


def test_invalid_weights(sql):
    with pytest.raises(ValueError):
        gen(sql, weights={"Nope#0": 1})
    with pytest.raises(ValueError):
        WeightedDecisionModel({"Table#0": -1})


def test_start_symbol_selection():
    c = compile_grammar('S ::= A "-" A\nA ::= "a" | "b"', start="A")
    assert all(g.expression in ("a", "b") for g in gen(c, count=10, seed=1))


def test_ast_normalization_arithmetic():
    c = compile_grammar(
        '@drop "+" "(" ")"\n@collapse Expr Term\n'
        'Expr ::= Term "+" Expr -> Add | Term\nTerm ::= "n" | "(" Expr ")"'
    )
    state = replay(c, ["Expr#0", "Term#0", "Expr#1", "Term#1", "Expr#1", "Term#0"])
    from app.core.nodes import normalize_ast
    ast = normalize_ast(c.grammar, state.tree())
    assert state.expression() == "n + ( n )"
    assert ast["type"] == "Add"
    assert [(ch["type"], ch["value"]) for ch in ast["children"]] == [("token", "n"), ("token", "n")]


def test_ast_is_none_without_rules(sql):
    from app.core.compiler import compile_grammar as cg
    c = cg('A ::= "a"')
    assert gen(c)[0].ast is None
    assert gen(sql)[0].ast is None


def test_ast_present_for_examples(example):
    assert all(g.ast is not None for g in gen(example, count=5, seed=0))


def test_custom_decision_model_plugs_in(sql):
    class First(DecisionModel):
        def select(self, state, available_actions):
            return available_actions[0]

    g = generate(sql, GenerationConfig(), model_factory=lambda seed: First())[0]
    assert g.expression == "SELECT id FROM Customers WHERE id = 100"


def test_model_cannot_cheat(sql):
    class Cheater(DecisionModel):
        def select(self, state, available_actions):
            node = TransitionEngine().focus(state)
            return Action("Table#0", "production", node.id, "Customers", production_id="Table#0", rule="Table", index=0)

    with pytest.raises(InvalidActionError):
        run_derivation(TransitionEngine(), sql, Cheater())


def test_random_model_uniformity(sql):
    e = TransitionEngine()
    s = e.initial_state(sql)
    s = e.transition(s, e.action_by_id(s, "Query#0"))
    m = RandomDecisionModel(0)
    picks = [m.select(s, e.available_actions(s)).production_id for _ in range(600)]
    assert all(150 < picks.count(p) < 250 for p in ("Attribute#0", "Attribute#1", "Attribute#2"))


def test_check_derivation_tree_detects_corruption(sql):
    tree = gen(sql, seed=0)[0].tree
    assert check_derivation_tree(sql.grammar, tree) == []
    tree["children"][0]["name"] = "SELEKT"
    assert check_derivation_tree(sql.grammar, tree)
    tree = gen(sql, seed=0)[0].tree
    tree["children"].pop()
    assert check_derivation_tree(sql.grammar, tree)
    tree = gen(sql, seed=0)[0].tree
    tree["children"][3]["production"] = None  # nœud non développé
    assert any("non développé" in p for p in check_derivation_tree(sql.grammar, tree))


def test_random_grammars_always_complete():
    """Grammaires aléatoires productives : la génération termine toujours dans les limites."""
    rng = random.Random(42)
    checked = 0
    for _ in range(40):
        names = ["A", "B", "C", "D"]
        lines = []
        for n in names:
            alts = []
            for _ in range(rng.randint(1, 3)):
                body = [rng.choice([f'"{n.lower()}"', rng.choice(names), '""']) for _ in range(rng.randint(0, 3))]
                alts.append(" ".join(body) or '""')
            lines.append(f"{n} ::= " + " | ".join(alts))
        c = compile_grammar("\n".join(lines))
        if not c.ok:
            continue
        depth = max(int(c.analysis.min_depth["A"]), 1) + rng.randint(0, 4)
        nodes = int(c.analysis.min_nodes["A"]) + rng.randint(0, 20)
        try:
            batch = gen(c, count=10, seed=1, max_depth=depth, max_nodes=nodes)
        except LimitsError:
            continue
        checked += 1
        for g in batch:
            assert check_derivation_tree(c.grammar, g.tree, "A", depth, nodes) == []
    assert checked > 10


def _walk(tree):
    stack = [tree]
    while stack:
        n = stack.pop()
        yield n
        stack.extend(n["children"])
