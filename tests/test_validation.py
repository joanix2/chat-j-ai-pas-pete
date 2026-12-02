from app.core.compiler import build_graph, compile_grammar

from .conftest import SQL_SPEC


def codes(c, severity=None):
    return [d.code for d in c.diagnostics if severity is None or d.severity == severity]


def test_spec_grammar_compiles_and_min_depth(sql):
    assert sql.ok and sql.start == "Query"
    a = sql.analysis
    assert a.min_depth["Table"] == 1
    assert a.min_depth["Condition"] == 0  # ε
    assert a.min_depth["Predicate"] == 2
    assert a.min_depth["Query"] == 2
    assert a.min_nodes["Query"] == 8  # Query, SELECT, Attribute+id, FROM, Table+t, Condition(ε)
    assert not a.recursive_rules


def test_undefined_reference():
    c = compile_grammar('A ::= B "x"')
    assert not c.ok
    errs = [d for d in c.diagnostics if d.code == "UNDEFINED_RULE"]
    assert len(errs) == 1 and "B" in errs[0].message and errs[0].line == 1


def test_non_productive_start_is_an_error():
    c = compile_grammar('A ::= A "x"')
    assert not c.ok
    assert "NON_PRODUCTIVE_START" in codes(c, "error")
    assert c.analysis.min_depth["A"] == float("inf")


def test_mutual_non_productive_cycle():
    c = compile_grammar('A ::= B\nB ::= A')
    assert "NON_PRODUCTIVE_START" in codes(c)
    assert c.analysis.productive == set()


def test_non_productive_secondary_rule_is_a_warning():
    c = compile_grammar('S ::= "a" | B\nB ::= B "b"')
    assert c.ok
    assert "NON_PRODUCTIVE" in codes(c, "warning")


def test_unreachable_rule_warning():
    c = compile_grammar('S ::= "a"\nZ ::= "z"')
    assert c.ok and "UNREACHABLE" in codes(c, "warning")


def test_recursive_grammar_analysis():
    c = compile_grammar('E ::= "n" | E "+" E | "(" F ")"\nF ::= E')
    assert c.ok
    assert c.analysis.recursive_rules == {"E", "F"}
    assert c.analysis.min_depth["E"] == 1
    assert c.analysis.min_depth["F"] == 2


def test_empty_productions_depth_and_nodes():
    c = compile_grammar('S ::= A B\nA ::= ""\nB ::= "b" | ε')
    assert c.analysis.min_depth["S"] == 1
    assert c.analysis.min_nodes["S"] == 3  # S, A, B


def test_empty_grammar_and_unknown_start():
    assert "EMPTY_GRAMMAR" in codes(compile_grammar(""))
    c = compile_grammar('A ::= "a"', start="Nope")
    assert "UNKNOWN_START" in codes(c, "error")
    assert compile_grammar('@start Z\nA ::= "a"').ok is False


def test_start_selection():
    c = compile_grammar(SQL_SPEC, start="Table")
    assert c.ok and c.start == "Table"
    assert c.analysis.reachable == {"Table"}
    assert "UNREACHABLE" in codes(c, "warning")


def test_graph_structure_preserves_order_and_marks_recursion():
    c = compile_grammar('E ::= E "+" "n" | "n" | ""')
    g = build_graph(c)
    kinds = {n["id"]: n["kind"] for n in g["nodes"]}
    assert kinds["nt:E"] == "nonterminal" and kinds["prod:E#0"] == "production" and kinds['t:+'] == "terminal"
    seq = [e for e in g["edges"] if e["source"] == "prod:E#0"]
    assert [(e["order"], e["target"]) for e in seq] == [(1, "nt:E"), (2, "t:+"), (3, "t:n")]
    assert seq[0]["recursive"] and not seq[1]["recursive"]
    alts = [e for e in g["edges"] if e["kind"] == "alternative"]
    assert [e["target"] for e in alts] == ["prod:E#0", "prod:E#1", "prod:E#2"]
    prods = {n["id"]: n for n in g["nodes"] if n["kind"] == "production"}
    assert prods["prod:E#0"]["recursive"] and not prods["prod:E#1"]["recursive"]
    assert prods["prod:E#2"]["empty"]
