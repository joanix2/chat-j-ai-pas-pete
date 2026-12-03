"""Plateforme de benchmark : import de schéma, extraction de l'ordre, comparaison SQL, taxonomie, beam search."""
import sqlite3

import pytest

from app.benchmarks import sql_compare as C
from app.benchmarks.datasets.sqlite_schema import SchemaHints, import_sqlite
from app.config import settings
from app.core.nlp.models import NLPConfig


@pytest.fixture()
def tiny_db(tmp_path):
    p = tmp_path / "tiny.sqlite"
    con = sqlite3.connect(p)
    con.executescript("""
        CREATE TABLE stadium (Stadium_ID int PRIMARY KEY, Name text, Capacity int);
        CREATE TABLE concert (concert_ID int PRIMARY KEY, Stadium_ID int NOT NULL UNIQUE, Year text,
                              FOREIGN KEY (Stadium_ID) REFERENCES stadium(Stadium_ID));
        INSERT INTO stadium VALUES (1, 'A', 100), (2, 'B', 500);
        INSERT INTO concert VALUES (1, 1, '2014');
    """)
    con.close()
    return p


def test_import_sqlite_types_keys_and_cardinalities(tiny_db):
    s = import_sqlite(tiny_db, "tiny", SchemaHints(table_display={"concert": "music concert"}))
    st = s.entity("stadium")
    assert [a.type for a in st.attributes] == ["INTEGER", "TEXT", "INTEGER"]
    assert st.attribute("Stadium_ID").primary_key
    (r,) = s.relationships
    assert (r.source, r.source_attribute, r.target, r.target_attribute) == ("concert", "Stadium_ID", "stadium",
                                                                            "Stadium_ID")
    # FK NOT NULL -> cible « 1 » ; FK UNIQUE -> association un-à-un
    assert r.target_cardinality == "1" and r.kind == "one_to_one" and r.source_cardinality == "0..1"
    assert s.entity("concert").display_name == "music concert"


def test_sql_facts_resolve_aliases_and_quoted_strings():
    f = C.facts('SELECT T2.name, count(*) FROM concert AS T1 JOIN stadium AS T2 ON T1.stadium_id = T2.stadium_id '
                'WHERE T2.name = "Glebe" GROUP BY T2.name ORDER BY count(*) DESC LIMIT 1')
    assert f.tables == {"concert", "stadium"}
    assert f.select == ["count(*)", "stadium.name"]
    assert f.where_values == {"glebe"} and f.where_columns == {"stadium.name"}
    assert f.order_limit[1] == "1"


def test_first_divergence_and_categories():
    gold = C.facts("SELECT name FROM singer WHERE age > 20")
    pred = C.facts("SELECT name FROM singer WHERE age < 20")
    assert C.first_divergence(pred, gold) == "where_operators"
    assert C.categorize(tier_supported=True, has_program=True, exec_error=False, correct=False, pred=pred,
                        gold=gold) == "where_operators"
    assert C.categorize(tier_supported=False, has_program=True, exec_error=False, correct=False, pred=pred,
                        gold=gold) == "unsupported_by_dsl"
    same = C.facts("SELECT singer.name FROM singer WHERE singer.age > 20")
    assert C.categorize(tier_supported=True, has_program=True, exec_error=False, correct=True, pred=same,
                        gold=gold) == "correct"


@pytest.mark.parametrize("question,direction,limit,hint", [
    ("Show the name of the youngest singer.", "ASC", 1, "age"),
    ("List the names of singers in descending order of their age.", "DESC", None, None),
    ("Show the top 3 oldest singers", "DESC", 3, "age"),
    ("Quels sont les chanteurs triés par âge décroissant ?", "DESC", None, None),
])
def test_ordering_extractor(question, direction, limit, hint):
    from app.services import pipeline
    a = pipeline().analyze(question, NLPConfig(), None, {})
    orders = [c for c in a.context["candidates"] if c["type"] == "ORDER"]
    assert orders, a.context["candidates"]
    v = orders[0]["normalized_value"]
    assert (v["direction"], v["limit"], v["hint"]) == (direction, limit, hint)


def test_superlative_that_selects_a_row_beats_the_aggregate_reading():
    from app.services import pipeline
    a = pipeline().analyze("Which stadium has the highest capacity?", NLPConfig(language="en"), None, {})
    pref = {c["type"] for c in a.context["candidates"] if c["raw_text"] == "highest" and c.get("preferred")}
    assert pref == {"ORDER"}
    a = pipeline().analyze("What is the maximum capacity?", NLPConfig(language="en"), None, {})
    pref = {c["type"] for c in a.context["candidates"] if c["raw_text"] == "maximum" and c.get("preferred")}
    assert pref == {"AGGREGATION"}


SPIDER = settings.external_dir / "spider" / "dev.json"


@pytest.mark.skipif(not SPIDER.is_file(), reason="Spider absent (scripts/fetch_spider.sh)")
def test_spider_end_to_end_run_is_scored_by_official_evaluator(tmp_path, monkeypatch):
    from app.benchmarks import runner as R
    monkeypatch.setattr(R, "runs_dir", lambda: tmp_path)
    cfg = R.RunConfig.from_dict({"engine": "heuristic", "db_ids": ["concert_singer"], "limit": 3,
                                 "official_report": True})
    res = R.Runner(cfg).run("t")
    s = res["summary"]
    assert s["n"] == 3 and s["all"]["execution"]["n"] == 3
    # le score par exemple et l'évaluateur officiel concordent
    assert abs(s["official"]["execution"]["all"] - s["all"]["execution"]["value"]) < 1e-3
    rec = R.load_records.__wrapped__("t") if hasattr(R.load_records, "__wrapped__") else None
    assert rec is None or len(rec) == 3


@pytest.mark.skipif(not SPIDER.is_file(), reason="Spider absent")
def test_beam_search_returns_valid_ranked_derivations():
    from app.benchmarks.datasets import get_dataset
    from app.core.compiler import compile_grammar
    from app.core.decision.heuristic import HeuristicDecisionModel
    from app.core.decision.search import beam_search
    from app.core.providers.registry import Context
    from app.core.transition import TransitionEngine
    from app.services import example_grammar, pipeline
    ds = get_dataset("spider")
    schema = ds.schema("concert_singer")
    ctx = pipeline().analyze("How many singers do we have?", NLPConfig(language="en"), schema, {}).context
    engine = TransitionEngine(Context({"schema": schema, "input": ctx}, limit=200), 16, 200)
    grammar = compile_grammar(example_grammar("relational_input")).require_ok()
    out = beam_search(engine, grammar, HeuristicDecisionModel(ctx, greedy=True), width=3)
    assert out and all(engine.is_terminal(s) for s, _, _ in out)
    assert [lp for _, _, lp in out] == sorted([lp for _, _, lp in out], reverse=True)


@pytest.mark.parametrize("question,counted", [
    ("Which city has the most flights?", True),
    ("What is the document id with least number of paragraphs?", True),
    ("Which shop has the largest number of products?", True),
    ("Which stadium has the highest capacity?", False),
    ("What is the most expensive product?", False),
])
def test_counted_superlatives(question, counted):
    from app.services import pipeline
    a = pipeline().analyze(question, NLPConfig(language="en"), None, {})
    orders = [c for c in a.context["candidates"] if c["type"] == "ORDER"]
    assert orders and any(c["normalized_value"]["counted"] for c in orders) == counted


def test_rank_groups_compiles_to_group_order_by_count():
    from app.compilers.sql import SQLCompiler
    from app.relational import plan as P
    city = P.Col("airports", "City", "TEXT")
    rel = P.Limit(P.Sort(P.Group(P.Join(P.Scan("flights"), "airports",
                                        ("flights", "DestAirport", "airports", "AirportCode")),
                                 city, P.Agg("COUNT", None), show_agg=False), None, "DESC"), 1)
    sql = SQLCompiler().compile_plan(rel).inlined
    assert "GROUP BY airports.City" in sql and "ORDER BY COUNT(*) DESC" in sql and "LIMIT 1" in sql
    assert sql.startswith("SELECT airports.City FROM")


def test_engine_defaults_reach_the_decision_model():
    from app.benchmarks.engines import engine_options
    o = engine_options("rules_reader_liquid", {"checkpoint": "x.pt"})
    assert o["engine_params"] == {"rules_weight": 1.0, "checkpoint": "x.pt"}
    assert engine_options("rules_reader_liquid", {"rules_weight": 0.5})["engine_params"]["rules_weight"] == 0.5


def test_column_profiles_and_numeric_plausibility(tmp_path):
    from app.db.profiles import column_profiles, plausible
    p = tmp_path / "p.sqlite"
    con = sqlite3.connect(p)
    con.executescript("""
        CREATE TABLE concert (concert_ID int PRIMARY KEY, Year text, Theme text);
        INSERT INTO concert VALUES (1, '2014', 'Free'), (2, '2015', 'Bleeding'), (6, '2014', 'Wide');
    """)
    con.close()
    s = import_sqlite(p, "p")
    prof = column_profiles(p, s)
    assert prof["concert.Year"]["numeric_text"] and prof["concert.Year"]["min"] == 2014
    assert "concert.Theme" not in prof
    assert not plausible(2014, prof["concert.concert_ID"]) and plausible(2015, prof["concert.Year"])


def test_short_value_needs_same_case(tiny_db):
    from app.services import pipeline
    schema = import_sqlite(tiny_db, "tiny")
    vals = {"stadium.Name": ["ARE", "CV"]}
    a = pipeline().analyze("What stadiums are there?", NLPConfig(language="en"), schema, vals)
    assert not [c for c in a.context["candidates"] if c["raw_text"] == "are" and c["type"] in ("ENTITY", "TEXT")]
    a = pipeline().analyze("Show the stadium CV", NLPConfig(language="en"), schema, vals)
    assert [c for c in a.context["candidates"] if c["raw_text"] == "CV"]


def _static_ok() -> bool:
    try:
        from app.core.decision.liquidnet import static_embeddings
        static_embeddings()
        return True
    except Exception:  # noqa: BLE001 - modèle absent du cache local
        return False


@pytest.mark.skipif(not _static_ok(), reason="embeddings statiques absents du cache local")
def test_liquidnet_schema_conditioning_and_roundtrip(tiny_db, tmp_path):
    import numpy as np
    import torch
    from app.core.decision.liquidnet import (LiquidBundle, LiquidDecisionNet, option_inputs, question_inputs,
                                             schema_inputs, static_embeddings)
    from app.core.decision.reader import SYM_DIM, Calibration
    from app.db.profiles import column_profiles
    emb = static_embeddings()
    schema = import_sqlite(tiny_db, "tiny")
    s = schema_inputs(schema, column_profiles(tiny_db, schema), emb)
    assert s["names"].shape == (8, emb.dim) and {"stadium", "concert.Year"} <= set(s["index"])
    links = [{"start": 9, "end": 17, "type": "ATTRIBUTE", "target": "stadium.Capacity", "preferred": True}]
    q = question_inputs("Show the capacity of stadiums", links, s["index"], emb)
    assert (q["node"] >= 0).sum() == 1
    o = option_inputs([{"kind": "attribute", "target": "stadium.Name", "label": "Name"},
                       {"kind": "attribute", "target": "stadium.Capacity", "label": "Capacity"}], s["index"], {}, emb)
    torch.manual_seed(0)
    net = LiquidDecisionNet(emb.dim, SYM_DIM, 0, 16).eval()
    with torch.no_grad():
        torch.nn.init.normal_(net.film.weight, std=0.5)  # conditionnement actif
        sym = torch.zeros(2, SYM_DIM)
        nodes, g = net.encode_schema(s)
        z1 = net.score(net.encode_question(q, nodes, g), nodes, o, sym)
        g2 = g + 1.0  # autre schéma -> autre dynamique pour la même question
        z2 = net.score(net.encode_question(q, nodes, g2), nodes, o, sym)
    assert not torch.allclose(z1, z2)
    path = tmp_path / "ln.pt"
    LiquidBundle(net, {}, Calibration(), {"emb_dim": emb.dim, "sym_dim": SYM_DIM, "d": 16}).save(path)
    back = LiquidBundle.load(path)
    with torch.no_grad():
        z3 = back.net.score(back.net.encode_question(q, *back.net.encode_schema(s)), back.net.encode_schema(s)[0], o, sym)
    assert np.allclose(z1.numpy(), z3.numpy(), atol=1e-5)
