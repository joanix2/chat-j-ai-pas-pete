from app.core.parser import parse_grammar

from .conftest import SQL_SPEC


def symbols(prod):
    return [(s.value, s.terminal) for s in prod.symbols]


def test_parse_spec_grammar():
    r = parse_grammar(SQL_SPEC)
    assert r.diagnostics == []
    g = r.grammar
    assert list(g.rules) == ["Query", "Table", "Attribute", "Condition", "Predicate", "Comparator", "Value"]
    assert symbols(g.rules["Query"][0]) == [
        ("SELECT", True), ("Attribute", False), ("FROM", True), ("Table", False), ("Condition", False)]
    assert [symbols(p) for p in g.rules["Table"]] == [[("Customers", True)], [("Orders", True)]]
    assert g.rules["Value"][1].symbols[0].value == "'Paris'"


def test_empty_production_forms():
    g = parse_grammar('A ::= "x" | "" | ε\n').grammar
    assert [p.symbols for p in g.rules["A"]] == [(symbols_of("x")), (), ()]
    assert g.rules["A"][1].text == "ε"


def symbols_of(value):
    from app.core.grammar import Symbol
    return (Symbol(value, True),)


def test_empty_terminal_inside_sequence_is_dropped():
    g = parse_grammar('A ::= "a" "" B\nB ::= "b"').grammar
    assert symbols(g.rules["A"][0]) == [("a", True), ("B", False)]


def test_alternatives_on_continuation_lines_and_comments():
    g = parse_grammar('# titre\nA ::= "a"   # fin\n  | "b"\n  | B\n\nB ::= "#"\n').grammar
    assert len(g.rules["A"]) == 3
    assert g.rules["B"][0].symbols[0].value == "#"
    assert [p.id for p in g.rules["A"]] == ["A#0", "A#1", "A#2"]


def test_escapes_and_single_quotes():
    g = parse_grammar(r'''A ::= "a\"b" | 'c' | "\n"''').grammar
    assert [p.symbols[0].value for p in g.rules["A"]] == ['a"b', "c", "\n"]


def test_labels_and_directives():
    r = parse_grammar('@start B\n@collapse A\n@drop "x" "y"\nA ::= "x" B -> Lab | B\nB ::= "b"')
    g = r.grammar
    assert r.diagnostics == []
    assert g.start == "B" and g.collapse == {"A"} and g.drop == {"x", "y"}
    assert g.rules["A"][0].label == "Lab" and g.rules["A"][1].label is None
    assert g.has_ast_rules


def test_duplicate_rule_is_merged_with_warning():
    r = parse_grammar('A ::= "a"\nA ::= "b"')
    assert [p.id for p in r.grammar.rules["A"]] == ["A#0", "A#1"]
    assert [d.code for d in r.diagnostics] == ["DUPLICATE_RULE"]


def test_syntax_errors_are_collected_with_positions():
    r = parse_grammar('A ::= "a" | \nB "b"\nC ::= "unterminated\nD ::= $ x\n')
    errors = [(d.line, d.code) for d in r.diagnostics if d.severity == "error"]
    assert (1, "SYNTAX") in errors  # alternative vide
    assert (2, "SYNTAX") in errors  # pas de ::=
    assert (3, "SYNTAX") in errors  # chaîne non terminée
    assert (4, "SYNTAX") in errors  # caractère inattendu


def test_unknown_directive():
    r = parse_grammar('@foo x\nA ::= "a"')
    assert [d.code for d in r.diagnostics] == ["UNKNOWN_DIRECTIVE"]


def test_empty_text():
    r = parse_grammar("   \n# rien\n")
    assert r.grammar.rules == {} and r.diagnostics == []
