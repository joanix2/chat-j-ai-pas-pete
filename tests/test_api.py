import json

import pytest
from fastapi.testclient import TestClient

from app.main import app

from .conftest import EXAMPLES, SQL_SPEC

client = TestClient(app)


def body(**extra):
    return {"grammar": SQL_SPEC, **extra}


def test_pages_and_static():
    r = client.get("/", follow_redirects=False)
    assert r.status_code in (302, 307) and r.headers["location"] == "/chat"
    for page, title in (("syntax", "Syntaxe"), ("semantics", "Sémantique"), ("decision", "Décision"), ("chat", "Chat"),
                        ("benchmark", "Benchmark")):
        r = client.get(f"/{page}?q=test")
        assert r.status_code == 200 and title in r.text, page
        # exactement cinq onglets
        assert r.text.count('class="nav-tab') == 5, page
    assert client.get("/static/js/vendor/d3.min.js").status_code == 200
    for js in ("common.js", "syntax.js", "semantics.js", "decision.js", "decision_bench.js", "chat.js", "grammar_graph.js",
               "ast_tree.js", "benchmark.js"):
        assert client.get(f"/static/js/{js}").status_code == 200, js
    for css in ("style.css", "app.css"):
        assert client.get(f"/static/css/{css}").status_code == 200


def test_validate_ok_and_errors():
    r = client.post("/api/grammar/validate", json=body()).json()
    assert r["ok"] and r["start"] == "Query"
    r = client.post("/api/grammar/validate", json={"grammar": 'A ::= B\nB ::= B "x"'}).json()
    assert not r["ok"]
    assert {d["code"] for d in r["diagnostics"]} >= {"NON_PRODUCTIVE_START"}
    r = client.post("/api/grammar/validate", json={"grammar": 'A ::= C "x"'}).json()
    assert any(d["code"] == "UNDEFINED_RULE" and d["line"] == 1 for d in r["diagnostics"])


def test_compile_reports_rules():
    r = client.post("/api/grammar/compile", json=body()).json()
    assert r["ok"] and [x["name"] for x in r["rules"]][0] == "Query"
    query = r["rules"][0]
    assert query["min_depth"] == 2 and query["productions"][0]["id"] == "Query#0"


def test_graph_endpoint():
    r = client.post("/api/grammar/graph", json=body()).json()
    kinds = {n["kind"] for n in r["nodes"]}
    assert kinds == {"nonterminal", "production", "terminal"}
    assert any(e["kind"] == "sequence" and e["order"] == 5 for e in r["edges"])


def test_graph_available_even_with_errors():
    r = client.post("/api/grammar/graph", json={"grammar": 'A ::= B "x"'}).json()
    assert not r["ok"] and any(n.get("undefined") for n in r["nodes"])


def test_examples_endpoint():
    r = client.get("/api/examples").json()
    assert {"sql", "arithmetic", "logic", "relational_input", "arithmetic_input"} <= {e["id"] for e in r}
    for e in r:
        c = client.post("/api/grammar/compile", json={"grammar": e["grammar"]}).json()
        assert c["ok"], e["id"]
    assert (EXAMPLES / "sql.bnf").read_text(encoding="utf-8") == next(e for e in r if e["id"] == "sql")["grammar"]


def test_transition_flow():
    r = client.post("/api/transition/init", json=body()).json()
    assert r["state"]["pending"][0] == [0, "Query"] and not r["state"]["terminal"]
    assert [a["production_id"] for a in r["actions"]] == ["Query#0"]

    traj = []
    for pid in ["Query#0", "Attribute#1"]:
        r = client.post("/api/transition/step", json=body(trajectory=traj, action=pid))
        assert r.status_code == 200, r.text
        r = r.json()
        traj = r["state"]["trajectory"]
        assert r["applied"]["production_id"] == pid
    assert traj == ["Query#0", "Attribute#1"]
    assert r["state"]["expression"] == "SELECT name FROM ‹Table› ‹Condition›"

    a = client.post("/api/transition/actions", json=body(trajectory=traj)).json()
    assert [x["production_id"] for x in a["actions"]] == ["Table#0", "Table#1"]


def test_transition_forbidden_action_is_rejected():
    r = client.post("/api/transition/step", json=body(trajectory=["Query#0"], action="Table#0"))
    assert r.status_code == 409 and "message" in r.json()["detail"]
    r = client.post("/api/transition/actions", json=body(trajectory=["Table#0"]))
    assert r.status_code == 409


def test_transition_infeasible_limits_and_bad_grammar():
    r = client.post("/api/transition/init", json=body(max_depth=1))
    assert r.status_code == 422
    r = client.post("/api/transition/init", json={"grammar": 'A ::= A'})
    assert r.status_code == 422 and r.json()["detail"]["diagnostics"]


def test_generate_reproducible_and_complete():
    req = body(count=5, seed=99, max_depth=8, max_nodes=60, weights={"Table#0": 5})
    a = client.post("/api/generate", json=req).json()
    b = client.post("/api/generate", json=req).json()
    assert a == b and a["seed"] == 99 and len(a["generations"]) == 5
    g = a["generations"][0]
    assert g["expression"].startswith("SELECT") and g["trajectory"][0]["available"]
    assert g["depth"] <= 8 and g["node_count"] <= 60


def test_generate_without_seed_returns_the_seed_used():
    a = client.post("/api/generate", json=body(count=2)).json()
    b = client.post("/api/generate", json=body(count=2, seed=a["seed"])).json()
    assert [g["expression"] for g in a["generations"]] == [g["expression"] for g in b["generations"]]


def test_generate_validation_errors():
    assert client.post("/api/generate", json=body(count=0)).status_code == 422
    assert client.post("/api/generate", json=body(weights={"Nope#1": 1})).status_code == 422
    assert client.post("/api/generate", json=body(weights={"Table#0": -1})).status_code == 422
    assert client.post("/api/generate", json=body(max_depth=1)).status_code == 422


def test_export_jsonl():
    r = client.post("/api/export", json=body(count=3, seed=5, format="jsonl"))
    assert r.status_code == 200 and "attachment" in r.headers["content-disposition"]
    lines = [json.loads(x) for x in r.text.strip().split("\n")]
    assert len(lines) == 3
    ex = lines[0]
    assert ex["grammar"] == SQL_SPEC and ex["grammar_id"] and ex["seed"] == 5
    assert ex["tree"]["name"] == "Query" and ex["expression"] and ex["actions"]
    step = ex["actions"][0]
    assert {"available", "selected", "selected_index", "forbidden"} <= step.keys()
    assert ex["validation"]["ground_truth"] is False


def test_export_json_without_grammar_text():
    r = client.post("/api/export", json=body(count=2, seed=5, format="json", include_grammar=False))
    data = r.json()
    assert data["count"] == 2 and data["examples"][0]["grammar"] is None and data["examples"][0]["grammar_id"]
    assert data["examples"][1]["seed"] == 6


def test_openapi_lists_endpoints():
    paths = client.get("/openapi.json").json()["paths"]
    for p in ["/api/grammar/validate", "/api/grammar/compile", "/api/grammar/graph", "/api/transition/init",
              "/api/transition/actions", "/api/transition/step", "/api/generate", "/api/export", "/api/examples"]:
        assert p in paths
