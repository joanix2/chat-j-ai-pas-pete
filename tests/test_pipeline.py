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
