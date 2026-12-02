import pytest

from app.core.compiler import compile_grammar
from app.core.transition import Action, InvalidActionError, LimitsError, TransitionEngine


def prod_action(node_id, pid):
    """Action de production construite hors du moteur (pour vérifier qu'elle est refusée)."""
    rule, _, index = pid.rpartition("#")
    return Action(pid, "production", node_id, pid, production_id=pid, rule=rule, index=int(index))


def act(engine, state, pid):
    return engine.action_by_id(state, pid)


def test_initial_state(sql):
    e = TransitionEngine()
    s = e.initial_state(sql)
    assert s.pending_symbols() == ["Query"]
    assert s.node_count == 1 and s.depth == 0 and not e.is_terminal(s)
    assert s.expression(partial=True) == "‹Query›"


def test_available_actions_are_productions_of_leftmost_pending(sql):
    e = TransitionEngine()
    s = e.transition(e.initial_state(sql), act(e, e.initial_state(sql), "Query#0"))
    # le non-terminal le plus à gauche est Attribute
    assert s.pending_symbols() == ["Attribute", "Table", "Condition"]
    assert [a.production_id for a in e.available_actions(s)] == ["Attribute#0", "Attribute#1", "Attribute#2"]
    assert s.node_count == 6 and s.depth == 1


def test_full_manual_derivation_and_terminal_state(sql):
    e = TransitionEngine()
    s = e.initial_state(sql)
    for pid in ["Query#0", "Attribute#1", "Table#1", "Condition#0", "Predicate#0",
                "Attribute#2", "Comparator#3", "Value#1"]:
        s = e.transition(s, act(e, s, pid))
    assert e.is_terminal(s) and e.available_actions(s) == []
    assert s.expression() == "SELECT name FROM Orders WHERE amount LIKE 'Paris'"
    assert s.depth == 4  # Query > Condition > Predicate > Attribute > "amount"


def test_empty_production_creates_childless_node(sql):
    e = TransitionEngine()
    s = e.initial_state(sql)
    for pid in ["Query#0", "Attribute#0", "Table#0", "Condition#1"]:
        s = e.transition(s, act(e, s, pid))
    assert e.is_terminal(s)
    cond = [n for n in s.nodes.values() if n.symbol == "Condition"][0]
    assert cond.children == () and cond.production == "Condition#1"
    assert s.expression() == "SELECT id FROM Customers"


def test_transition_is_deterministic_and_pure(sql):
    e = TransitionEngine()
    s0 = e.initial_state(sql)
    a = act(e, s0, "Query#0")
    s1, s2 = e.transition(s0, a), e.transition(s0, a)
    assert s1.tree() == s2.tree() and s1.pending == s2.pending
    assert s0.node_count == 1 and s0.pending == (0,)  # s0 inchangé


def test_forbidden_transitions(sql):
    e = TransitionEngine()
    s0 = e.initial_state(sql)
    a = act(e, s0, "Query#0")
    s1 = e.transition(s0, a)
    with pytest.raises(InvalidActionError):  # production d'une autre règle
        e.transition(s0, type(a)(0, "Table#0", "Table", 0, '"Customers"'))
    with pytest.raises(InvalidActionError):  # production inexistante
        e.transition(s0, type(a)(0, "Query#9", "Query", 9, ""))
    with pytest.raises(InvalidActionError):  # mauvais nœud (ce n'est pas le plus à gauche)
        e.transition(s1, type(a)(3, "Table#0", "Table", 0, ""))
    with pytest.raises(InvalidActionError):  # nœud déjà développé
        e.transition(s1, a)
    with pytest.raises(InvalidActionError):
        e.action_by_id(s0, "Nope#0")


def test_no_action_on_terminal_state(sql):
    e = TransitionEngine()
    s = e.initial_state(sql)
    for pid in ["Query#0", "Attribute#0", "Table#0", "Condition#1"]:
        s = e.transition(s, act(e, s, pid))
    with pytest.raises(InvalidActionError):
        e.transition(s, prod_action(s.nodes[0].id, "Query#0"))


def test_depth_limit_masks_recursive_alternatives(recursive):
    # E ::= E "+" E | "(" E ")" | "n" ; profondeur max 1 : seule E#2 ("n") tient
    e = TransitionEngine(max_depth=1, max_nodes=50)
    s = e.initial_state(recursive)
    assert [a.production_id for a in e.available_actions(s)] == ["E#2"]
    with pytest.raises(InvalidActionError):
        e.transition(s, prod_action(s.nodes[0].id, "E#0"))


def test_depth_two_allows_one_level_of_recursion(recursive):
    e = TransitionEngine(max_depth=2, max_nodes=50)
    s = e.initial_state(recursive)
    assert {a.production_id for a in e.available_actions(s)} == {"E#0", "E#1", "E#2"}
    s = e.transition(s, act(e, s, "E#0"))  # les deux E enfants (profondeur 1) n'ont plus de marge
    assert [a.production_id for a in e.available_actions(s)] == ["E#2"]


def test_node_limit_masks_actions(recursive):
    # E#1 = "(" E ")" coûte au minimum 5 nœuds, E#0 = E "+" E en coûte 6
    def ids(max_nodes):
        e = TransitionEngine(max_depth=10, max_nodes=max_nodes)
        return {a.production_id for a in e.available_actions(e.initial_state(recursive))}

    assert ids(3) == {"E#2"}
    assert ids(5) == {"E#1", "E#2"}
    assert ids(6) == {"E#0", "E#1", "E#2"}
    with pytest.raises(LimitsError):
        TransitionEngine(max_depth=10, max_nodes=1).initial_state(recursive)


def test_infeasible_limits_rejected(sql):
    with pytest.raises(LimitsError):
        TransitionEngine(max_depth=1).initial_state(sql)  # profondeur minimale 2
    with pytest.raises(LimitsError):
        TransitionEngine(max_nodes=7).initial_state(sql)  # 8 nœuds minimum
    TransitionEngine(max_depth=2, max_nodes=8).initial_state(sql)


def test_invalid_grammar_rejected():
    from app.core.grammar import GrammarError
    with pytest.raises(GrammarError):
        TransitionEngine().initial_state(compile_grammar('A ::= A "x"'))


def test_every_state_reachable_by_masked_actions_can_terminate(recursive):
    """Invariant : un état non terminal a toujours au moins une action disponible."""
    import random
    for seed in range(30):
        rng = random.Random(seed)
        e = TransitionEngine(max_depth=rng.randint(1, 6), max_nodes=rng.randint(1, 25))
        try:
            s = e.initial_state(recursive)
        except LimitsError:
            continue
        while not e.is_terminal(s):
            actions = e.available_actions(s)
            assert actions
            s = e.transition(s, rng.choice(actions))
        assert s.depth <= e.max_depth and s.node_count <= e.max_nodes
