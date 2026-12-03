"""API des quatre onglets : chat, sémantique, décision, schémas multiples, corpus du benchmark."""
import pytest
from fastapi.testclient import TestClient

from app.benchmarks.corpus import Corpus, convert_schema
from app.config import settings
from app.core.semantics.search import SemanticSearch
from app.main import app
from app.schema.model import Attribute as A
from app.schema.model import Entity, Relationship, Schema

client = TestClient(app)


# -- recherche sémantique ------------------------------------------------------------------------------------
def market() -> Schema:
    return Schema(name="market", entities=[
        Entity(name="Users", display_name="Utilisateurs", attributes=[
            A(name="id", type="INTEGER", primary_key=True, nullable=False), A(name="name", type="TEXT")]),
        Entity(name="Orders", display_name="Commandes", aliases=["commande", "commandes"], attributes=[
            A(name="id", type="INTEGER", primary_key=True, nullable=False),
            A(name="buyer_id", type="INTEGER"), A(name="seller_id", type="INTEGER"),
            A(name="ordered_at", type="DATE", display_name="Date de commande"),
            A(name="delivered_at", type="DATE", display_name="Date de livraison", aliases=["livrée le"]),
            A(name="estimated_amount", type="FLOAT", display_name="Montant estimé", unit="EUR"),
            A(name="actual_amount", type="FLOAT", display_name="Montant réel", aliases=["montant facturé"], unit="EUR")]),
    ], relationships=[
        Relationship(source="Orders", source_attribute="buyer_id", target="Users", target_attribute="id",
                     role="acheteur", aliases=["client", "acquéreur"]),
        Relationship(source="Orders", source_attribute="seller_id", target="Users", target_attribute="id",
                     role="vendeur", aliases=["marchand"]),
    ])


@pytest.mark.parametrize("phrase,expected,other", [
    ("acheteur", "Orders.buyer_id", "Orders.seller_id"),
    ("vendeur", "Orders.seller_id", "Orders.buyer_id"),
    ("date de livraison", "Orders.delivered_at", "Orders.ordered_at"),
    ("date de commande", "Orders.ordered_at", "Orders.delivered_at"),
    ("montant estimé", "Orders.estimated_amount", "Orders.actual_amount"),
    ("montant réel", "Orders.actual_amount", "Orders.estimated_amount"),
])
def test_semantic_search_separates_close_concepts(phrase, expected, other):
    s = SemanticSearch(market())
    r = s.rank(phrase, [expected, other])
    assert r["ranking"][0] == expected, r
    assert r["scores"][expected] > r["scores"][other]


def test_semantic_search_endpoint_reports_components():
    r = client.post("/api/semantics/search", json={"text": "montant moyen des commandes", "encoder": "char_ngrams"})
    assert r.status_code == 200, r.text
    top = r.json()["results"][0]["candidates"][0]
    assert set(top["components"]) == {"lexical", "synonym", "orthographic", "embedding", "structural"}
    # sans encodeur, l'embedding n'est pas calculé : None, jamais une valeur inventée
    r = client.post("/api/semantics/search", json={"text": "commandes", "encoder": "none"}).json()
    assert r["results"][0]["candidates"][0]["components"]["embedding"] is None
    assert client.post("/api/semantics/search", json={"text": "x", "encoder": "inconnu"}).status_code == 422
    enc = client.get("/api/semantics/encoders").json()
    assert {e["name"] for e in enc["encoders"]} >= {"none", "char_ngrams", "liquid"}


# -- chat --------------------------------------------------------------------------------------------------------
def test_chat_conversation_roundtrip():
    c = client.post("/api/chat/conversations", json={}).json()
    r = client.post(f"/api/chat/conversations/{c['id']}/messages", json={"question": "Combien de commandes ?"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["response"]["status"] == "answered"
    assert body["conversation"]["name"] == "Combien de commandes ?"
    doc = client.get(f"/api/chat/conversations/{c['id']}").json()
    assert [m["role"] for m in doc["payload"]["messages"]] == ["user", "assistant"]
    assert any(x["id"] == c["id"] for x in client.get("/api/chat/conversations").json())
    assert client.delete(f"/api/chat/conversations/{c['id']}").json() == {"ok": True}
    assert client.get(f"/api/chat/conversations/{c['id']}").status_code == 404


def test_answer_rejects_unknown_model_and_schema():
    assert client.post("/api/answer", json={"question": "x", "model": "gpt"}).status_code == 422
    assert client.post("/api/answer", json={"question": "x", "schema_name": "nope"}).status_code == 404


# -- décision ----------------------------------------------------------------------------------------------------
def test_decision_models_and_estimator():
    m = client.get("/api/decision/models").json()
    names = {x["name"]: x for x in m["models"]}
    assert set(names) == {"random", "weighted", "heuristic", "liquid", "camembert", "liquidnet", "manual", "neural",
                          "embedding", "llm", "energy", "hybrid"}
    assert names["liquid"]["conditioned"] and "available" in names["liquid"]
    assert names["camembert"]["conditioned"] and "available" in names["camembert"]
    assert names["heuristic"]["conditioned"] and not names["random"]["conditioned"]
    assert set(m["experiments"]) == set("ABCDEFGH")
    e = client.get("/api/decision/estimate?arch=gru&hidden=32&layers=1&encoder=LFM2.5-Encoder-230M").json()
    assert e["decision_head"]["params"] > 0 and e["total"]["params"] == e["decision_head"]["params"] + 230_000_000
    assert client.get("/api/decision/estimate?arch=nope").status_code == 422


def test_generation_with_question_records_probabilities():
    from app.services import example_grammar

    r = client.post("/api/generate", json={"grammar": example_grammar("relational_input"), "question": "Combien de commandes ?",
                                           "model": "heuristic", "greedy": True, "count": 1, "seed": 0,
                                           "max_depth": settings.max_depth, "execute": True})
    assert r.status_code == 200, r.text
    g = r.json()["generations"][0]
    assert g["compiled"]["ok"] and g["compiled"]["result"]["rows"]
    assert any(s["probabilities"] for s in g["trajectory"])


def test_jobs_unknown_id():
    assert client.get("/api/jobs/unknown").status_code == 404


# -- schémas multiples -------------------------------------------------------------------------------------------
def test_create_activate_and_delete_schema():
    lst = client.get("/api/schema/list").json()
    first = lst["active"]
    s = market().model_dump(mode="json")
    r = client.put("/api/schema?create=true", json=s)
    assert r.status_code == 200, r.text
    assert client.get("/api/schema/list").json()["active"] == "market"
    assert client.put("/api/schema?create=true", json=s).status_code == 409
    assert client.get("/api/data/tables").json()  # base créée depuis le schéma et peuplée (Faker)
    assert client.post(f"/api/schema/activate/{first}").status_code == 200
    assert client.delete("/api/schema/market").json()["active"] == first
    assert client.post("/api/schema/activate/market").status_code == 404


# -- corpus du benchmark (facultatif) ----------------------------------------------------------------------------
corpus = Corpus(settings.benchmark_dir)


@pytest.mark.skipif(not corpus.available, reason="corpus neurosymbolic_benchmark absent")
def test_corpus_schemas_convert_and_summary():
    for sid in corpus.raw_schemas:
        s = convert_schema(corpus.raw_schemas[sid])
        assert not s.has_errors(), sid
    summary = client.get("/api/decision/corpus").json()
    assert summary["available"] and sum(v["examples"] for v in summary["splits"].values()) > 0
