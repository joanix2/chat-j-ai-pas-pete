"""Pipeline commun question -> AST -> SQL -> résultat : statuts honnêtes, rendus dérivés de l'AST, BetweenDates."""
from datetime import date

import pytest

from app import services as S
from app.core.nlp.models import NLPConfig
from app.relational.explain import describe_relational

REF = NLPConfig(reference_date=date(2026, 12, 2))


def ask(q, **kw):
    return S.answer_question(q, nlp=REF, **kw)


def test_count_is_answered_with_real_result():
    r = ask("Combien de commandes ?")
    assert r["status"] == "answered" and r["reliable"]
    assert r["program"]["dsl"] == "Aggregate(Scan(Orders), Count(*))"
    assert r["program"]["sql"] == "SELECT COUNT(*) AS count_all FROM Orders"
    n = S.workspace().db.rows("Orders", limit=1)["total"]
    assert r["result"]["rows"] == [[n]]
    assert r["reformulation"] == "Compter les commandes."
    assert [s["step"] for s in r["pipeline"]][0] == "syntax" and r["pipeline"][-1]["step"] == "response"
    assert all(s["status"] != "error" for s in r["pipeline"])


def test_between_dates_is_half_open():
    r = ask("Quel est le montant moyen des commandes du 1 au 30 novembre 2026 ?")
    assert r["status"] == "answered"
    p = r["program"]
    assert 'BetweenDates(Orders.ordered_at, "2026-11-01", "2026-12-01")' in p["dsl"]
    assert ">= :p1" in p["sql"] and "< :p2" in p["sql"] and "<=" not in p["sql"]
    assert p["params"] == {"p1": "2026-11-01", "p2": "2026-12-01"}
    assert "inclus" in r["reformulation"] and "exclu" in r["reformulation"]


def test_reformulation_and_dsl_come_from_the_ast():
    r = ask("Quelles commandes dépassent 500 euros ?")
    d = describe_relational(r["program"]["ast"], S.workspace().schema)
    assert d["dsl"] == r["program"]["dsl"] and d["reformulation"] == r["reformulation"]
    assert "GreaterThan(Orders.total, 500)" in r["program"]["dsl"]


def test_arithmetic_question():
    r = ask("Combien fait vingt-deux plus trois ?")
    assert r["status"] == "answered" and r["result"] == {"kind": "value", "value": 25, "expression": "22 + 3"}


def test_off_topic_question_fails_without_inventing():
    r = ask("Quelle est la météo demain ?")
    assert r["status"] == "failed" and not r["reliable"]
    assert r["program"] is None and r["result"] is None
    assert r["clarification"]


def test_uninterpreted_participle_blocks_answered():
    # « livrées » n'est relié à rien : le comptage de toutes les commandes ne doit pas passer pour fiable
    r = ask("Combien de commandes ont été livrées ?")
    assert r["status"] == "partial" and not r["reliable"]
    assert any(a["kind"] == "uninterpreted" and a["fragment"] == "livrées" for a in r["ambiguities"])
    assert "livrées" in r["clarification"]


def test_request_verbs_do_not_block_answered():
    r = ask("Affiche les clients de plus de 30 ans")
    assert r["status"] == "answered", r["warnings"]
    assert "GreaterThan(Customers.age, 30)" in r["program"]["dsl"]


def test_unconditioned_model_is_never_reliable():
    r = ask("Combien de commandes ?", model="random", seed=3)
    assert r["status"] in ("unreliable", "failed") and not r["reliable"]
    if r["status"] == "unreliable":
        assert "pas une réponse" in r["warnings"][0]


def test_decisions_carry_probabilities():
    r = ask("Quels clients habitent à Paris ?")
    multi = [d for d in r["decisions"] if d["available"] > 1]
    assert multi and all(d["selected"]["probability"] is not None for d in multi)
    for d in multi:
        assert abs(sum(c["probability"] for c in d["candidates"]) - 1) < 1e-6 or len(d["candidates"]) < d["available"]


def test_neural_without_training_is_refused():
    from app.core.decision.learned import REGISTRY

    if REGISTRY.list():
        pytest.skip("un modèle neuronal est déjà enregistré")
    r = ask("Combien de commandes ?", model="neural")
    assert r["status"] == "failed"


# -- correctifs issus des questions libres (au-delà du corpus templatisé) ---------------------------------------
def _count(sql: str) -> int:
    import sqlite3

    with sqlite3.connect(S.environment(S.workspace().schema).db_path) as db:
        return db.execute(sql).fetchone()[0]


def test_month_typo_is_corrected_to_the_month_not_a_frequent_word():
    # « novmbre » -> « novembre » (et non « nombre », plus fréquent mais qui ferait perdre le mois)
    r = ask("Combien de commandes passées en novmbre 2026 ?")
    assert r["status"] == "answered"
    assert 'BetweenDates(Orders.ordered_at, "2026-11-01", "2026-12-01")' in r["program"]["dsl"]
    assert [c["suggestion"] for c in r["analysis_summary"]["corrections"]] == ["novembre"]


def test_inflected_forms_are_not_corrected():
    r = ask("Quels produits sont liés aux commandes ?")
    assert not any(c["original"] == "liés" for c in r["analysis_summary"]["corrections"])


def test_boolean_attribute_becomes_a_filter_and_negation_flips_it():
    yes = ask("Combien y a-t-il de produits en stock ?")
    no = ask("Combien de produits ne sont pas en stock ?")
    assert "Equal(Products.in_stock, true)" in yes["program"]["dsl"]
    assert "Equal(Products.in_stock, false)" in no["program"]["dsl"]
    assert yes["status"] == no["status"] == "answered"
    # les produits dont le stock est inconnu (NULL) ne sont ni « en stock » ni « pas en stock »
    assert yes["result"]["rows"][0][0] + no["result"]["rows"][0][0] == _count(
        "SELECT COUNT(*) FROM Products WHERE in_stock IS NOT NULL")


def test_negated_value_gives_not_equal():
    r = ask("Combien de clients n'habitent pas à Paris ?")
    assert r["status"] == "answered" and 'NotEqual(Customers.city, "Paris")' in r["program"]["dsl"]


def test_disjunction_gives_or():
    r = ask("Clients de Lyon ou de Paris")
    assert r["status"] == "answered" and "Or(" in r["program"]["dsl"] and "And(" not in r["program"]["dsl"]
    n = _count("SELECT COUNT(*) FROM Customers WHERE city IN ('Lyon', 'Paris')")
    assert r["result"]["total"] == n if "total" in r["result"] else len(r["result"]["rows"]) == n


def test_text_value_and_numeric_comparator_combine():
    r = ask("Clients de Lyon de plus de 30 ans")
    assert r["status"] == "answered"
    assert 'Equal(Customers.city, "Lyon")' in r["program"]["dsl"] and "GreaterThan(Customers.age, 30)" in r["program"]["dsl"]


def test_between_numbers():
    r = ask("Clients âgés entre 30 et 40 ans")
    assert r["status"] == "answered" and "Between(Customers.age, 30, 40)" in r["program"]["dsl"]


def test_total_amount_is_a_sum():
    r = ask("Quel est le montant total des commandes ?")
    assert r["status"] == "answered" and "Sum(Orders.total)" in r["program"]["dsl"]


def test_attribute_of_another_table_implies_a_join():
    r = ask("Quelle est la quantité totale commandée ?")
    assert r["status"] == "answered" and "Sum(OrderItems.quantity)" in r["program"]["dsl"]


def test_proper_noun_is_not_fuzzy_linked_to_a_column():
    # « Paris » ressemble à « prix » : ce doit rester une valeur de ville
    r = ask("Quel est l'âge moyen des clients de Paris ?")
    assert r["status"] == "answered" and 'Equal(Customers.city, "Paris")' in r["program"]["dsl"]


@pytest.mark.parametrize("question,kind", [
    ("Quel est le produit le plus cher ?", "guess"),        # colonne agrégée non nommée (prix ? poids ?)
    ("Nombre de commandes par client", "grouping"),         # regroupement demandé, absent du programme
    ("Quels clients s'appellent Martin ?", "unknown_value"),  # égalité exacte sur un nom partiel : vide
])
def test_semantic_gaps_block_answered(question, kind):
    r = ask(question)
    assert r["status"] != "answered" and not r["reliable"]
    assert any(a["kind"] == kind for a in r["ambiguities"]), r["ambiguities"]
    assert r["clarification"]


def test_schema_term_typo_beats_a_closer_rare_word():
    # « comand » -> « commande » (terme du schéma, distance 2) et non « romand » (mot courant, distance 1)
    r = ask("Affiche les comand de plus de deux cent cinquante euros depuis janvier")
    # accord avec « les » : la forme plurielle attestée est proposée
    assert [(c["original"], c["suggestion"]) for c in r["analysis_summary"]["corrections"]] == [("comand", "commandes")]
    assert r["status"] == "answered"
    assert "GreaterThan(Orders.total, 250)" in r["program"]["dsl"]
    assert 'GreaterEqual(Orders.ordered_at, "2026-01-01")' in r["program"]["dsl"]


@pytest.mark.parametrize("question,working", [
    ("Combien de comande ?", "Combien de commandes ?"),
    ("Le clint de Lyon", "Le client de Lyon"),
])
def test_correction_agrees_with_determiner(question, working):
    assert ask(question)["analysis_summary"]["working"] == working


def test_grouping_key_must_match_the_grouped_noun():
    # « chaque client » : un regroupement par date de commande répondrait à une autre question
    r = ask("Combien de commandes a passé chaque client ?")
    assert r["status"] != "answered"
    assert any(a["kind"] == "grouping" for a in r["ambiguities"]) or r["status"] == "partial"
    ok = ask("Combien de commandes par statut ?")
    assert ok["status"] == "answered" and "GroupBy" in ok["program"]["dsl"]
