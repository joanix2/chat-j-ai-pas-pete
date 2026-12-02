"""Modèle de décision « lecteur Liquid » : calibration, ensemble conforme, abstention, intégration au pipeline."""
from datetime import date

import numpy as np
import pytest

pytest.importorskip("torch")

from app import services as S  # noqa: E402
from app.core.decision import reader as R  # noqa: E402
from app.core.nlp.models import NLPConfig  # noqa: E402

REF = NLPConfig(reference_date=date(2026, 12, 2))


def ask(q, **kw):
    return S.answer_question(q, nlp=REF, **kw)


def test_conformal_quantile_is_the_finite_sample_rank():
    # n = 9, alpha = 0.1 -> rang ceil(10 * 0.9) = 9 : le plus grand score
    p_true = [0.95, 0.9, 0.99, 0.8, 0.97, 0.6, 0.99, 0.92, 0.85]
    assert R.conformal_qhat(p_true, 0.1) == pytest.approx(0.4)
    assert R.conformal_qhat([], 0.1) == 1.0


def test_prediction_set_can_be_empty_single_or_multiple():
    cal = R.Calibration(qhat=0.3)
    assert cal.prediction_set([0.9, 0.05, 0.05]) == [0]
    assert cal.prediction_set([0.5, 0.45, 0.05]) == []  # aucune option assez sûre : abstention
    assert R.Calibration(qhat=0.6).prediction_set([0.5, 0.45, 0.05]) == [0, 1]


def test_temperature_scaling_softens_overconfident_logits():
    rng = np.random.default_rng(0)
    logits, ys = [], []
    for _ in range(300):
        y = int(rng.integers(3))
        z = rng.normal(0, 1, 3)
        z[y] += 1.0
        logits.append(z * 6)  # logits trop confiants (bonne réponse ~ 60 %)
        ys.append(y if rng.random() < 0.9 else int(rng.integers(3)))
    assert R.fit_temperature(logits, ys) > 1.5


def test_small_calibration_set_does_not_claim_unsupported_coverage():
    assert R.conformal_qhat([0.99] * 8, alpha=0.01) == 1.0
    with pytest.raises(ValueError, match="alpha"):
        R.conformal_qhat([0.9], alpha=0)


def test_temperature_respects_multiple_correct_actions_and_their_order():
    logits = [np.array([9.0, -4.0, -5.0])] * 10
    assert R.fit_temperature(logits, [[0, 1]] * 10) == R.fit_temperature(logits, [[1, 0]] * 10)
    assert R.fit_temperature(logits, [[0, 1]] * 10) < 1


def test_reader_profiles_do_not_leak_liquid_revision():
    from app.core.decision.backbones import reader_spec

    assert reader_spec("camembert").revision is None
    assert reader_spec("almanach/camembert-base").backend == "auto"
    assert reader_spec("liquid").revision == R.DEFAULT_REVISION
    assert reader_spec("local/model", revision="custom", backend="lfm2").revision == "custom"
    assert R.checkpoint_path("camembert") != R.checkpoint_path("liquid")


def test_camembert_loader_uses_native_weights_locally(monkeypatch, tmp_path):
    """Vrai chargement Transformers d'un minuscule CamemBERT local, sans poids préentraînés ni réseau."""
    transformers = pytest.importorskip("transformers")
    torch = pytest.importorskip("torch")
    cfg = transformers.CamembertConfig(vocab_size=20, hidden_size=12, num_hidden_layers=1,
                                       num_attention_heads=3, intermediate_size=24)
    model = transformers.CamembertModel(cfg)
    model.save_pretrained(tmp_path)
    calls = []

    def tokenizer(name, **kwargs):
        calls.append(kwargs)
        return object()

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", tokenizer)
    reader = R.FrozenReader(str(tmp_path))
    assert calls == [{"revision": None, "trust_remote_code": False, "local_files_only": True}]
    assert reader.dim == 12 and not reader.model.training
    assert not any(p.requires_grad for p in reader.model.parameters())
    assert torch.equal(reader.model.embeddings.word_embeddings.weight, model.embeddings.word_embeddings.weight)


def test_reader_records_cached_revision_when_transformers_omits_commit_hash(monkeypatch):
    from types import SimpleNamespace
    hub = pytest.importorskip("huggingface_hub")
    import torch

    model = torch.nn.Linear(12, 12)
    model.config = SimpleNamespace(hidden_size=12)
    monkeypatch.setattr(R, "load_encoder", lambda *a: (object(), model))
    monkeypatch.setattr(hub, "try_to_load_from_cache",
                        lambda *a: "/cache/models--example/snapshots/immutable-revision/config.json")
    reader = R.FrozenReader("example/model")
    assert reader.revision == "immutable-revision"


def test_bundle_preserves_reader_configuration_and_legacy_defaults(tmp_path):
    import torch

    bundle = R.ReaderBundle(R.ReaderHead(12, 8), R.Calibration(), "almanach/camembert-base", "fixed",
                            np.zeros((1, 12), np.float32), {}, "auto", 128)
    path = tmp_path / "reader.pt"
    bundle.save(path)
    restored = R.ReaderBundle.load(path)
    assert (restored.reader_backend, restored.reader_max_length, restored.reader_revision) == ("auto", 128, "fixed")
    old = torch.load(path, weights_only=True)
    del old["reader_backend"], old["reader_max_length"]
    torch.save(old, path)
    restored = R.ReaderBundle.load(path)
    assert restored.reader_backend is None and restored.reader_max_length == 64


def test_training_splits_keep_paraphrases_together():
    import random
    from app.core.decision.reader_train import split_groups

    items = [{"group": str(g), "question": f"{g}-{i}"} for g in range(10) for i in range(3)]
    train, cal = split_groups(items, random.Random(0), 0.3, "test")
    assert len(train) + len(cal) == len(items)
    assert not {x["group"] for x in train} & {x["group"] for x in cal}
    assert (train, cal) == split_groups(items, random.Random(0), 0.3, "test")
    with pytest.raises(ValueError, match="deux groupes"):
        split_groups(items[:3], random.Random(0), 0.3, "test")


def test_training_splits_keep_shared_questions_and_transitive_groups_together():
    import random
    from app.core.decision.reader_train import split_groups

    items = [{"group": g, "question": q} for g, q in
             [("a", "Même question"), ("b", "  MÊME   QUESTION "), ("b", "autre"),
              ("c", "autre"), ("d", "indépendant"), ("e", "séparé")]]
    for seed in range(10):
        train, held = split_groups(items, random.Random(seed), 0.4, "test")
        side = {it["group"] for it in train}
        assert {"a", "b", "c"} <= side or not {"a", "b", "c"} & side
        assert len(train) + len(held) == len(items)


def test_reader_head_learns_valid_sets_and_masks_padding():
    import torch
    from app.core.decision.reader_train import set_loss

    torch.manual_seed(3)
    head = R.ReaderHead(12, 8, dropout=0)
    inputs = (torch.randn(2, 4, 12), torch.ones(2, 4, dtype=torch.bool), torch.randn(2, 3, 12),
              torch.randn(2, 3, R.SYM_DIM), torch.tensor([[True, True, False], [True, True, True]]))
    good = torch.tensor([[False, True, False], [True, False, True]])
    initial = set_loss(head(*inputs), good).item()
    opt = torch.optim.Adam(head.parameters(), lr=0.02)
    for _ in range(20):
        opt.zero_grad()
        loss = set_loss(head(*inputs), good)
        loss.backward()
        opt.step()
    logits = head(*inputs)
    assert set_loss(logits, good).item() < initial / 5
    assert torch.softmax(logits, -1)[0, 2] == 0


def test_missing_camembert_checkpoint_never_falls_back_to_heuristic(monkeypatch, tmp_path):
    from app.core.decision.factory import build_factory

    monkeypatch.setattr(R, "checkpoint_path", lambda profile="liquid": tmp_path / f"{profile}.pt")
    with pytest.raises(ValueError, match="indisponible"):
        build_factory("camembert", input_context={"question": "Combien de clients ?"})


def test_training_roundtrip_keeps_calibration_out_of_center(monkeypatch, tmp_path):
    """Exécute entraînement, calibration et sauvegarde ; seul le lecteur / corpus est miniature."""
    import argparse
    import itertools
    import zlib
    from app.core.decision import reader_train as T
    from app.benchmarks.corpus import Corpus

    class TinyReader:
        dim = 12

        def __init__(self, name, revision=None, **kw):
            self.name, self.revision = name, "resolved-revision"
            self.backend, self.max_length = kw["backend"], kw["max_length"]

        def tokens(self, text):
            return np.random.default_rng(zlib.crc32(text.encode())).normal(size=(3, self.dim)).astype(np.float32)

        def pooled(self, texts):
            return np.stack([self.tokens(t).mean(0) for t in texts])

    items = [{"group": str(i), "question": f"question {i}", "source": "test",
              "steps": [{"texts": [f"option {i}", "autre"],
                         "sym": np.zeros((2, R.SYM_DIM), np.float32), "good": [0]}]} for i in range(24)]
    monkeypatch.setattr(T, "FrozenReader", TinyReader)
    monkeypatch.setattr(T, "synthetic_examples", lambda *a: list(items))
    monkeypatch.setattr(T, "collect", lambda nlp, examples, *a: (examples, {"labelled": len(examples)}))
    monkeypatch.setattr(Corpus, "available", property(lambda self: False))
    args = argparse.Namespace(reader="camembert", revision=None, backend=None, allow_download=False,
                              reference_date="2026-12-02", max_length=128, alpha=0.1, seed=7, synthetic=24,
                              no_corpus=True, budget=10, dim=8, epochs=2, patience=2, batch=16, lr=0.01,
                              ablate_reader=False, out=str(tmp_path / "reader.pt"))
    result = T.train(args)
    partitions = result["meta"]["partitions"]
    for a, b in itertools.combinations(partitions.values(), 2):
        assert not set(a["groups"]) & set(b["groups"])
    bundle = R.ReaderBundle.load(tmp_path / "reader.pt")
    fit = [it for it in items if it["group"] in partitions["fit"]["groups"]]
    expected = T.fit_center(TinyReader("test", backend="auto", max_length=128), fit)
    np.testing.assert_allclose(bundle.head.mu.numpy(), expected)
    assert bundle.train_questions.shape[0] == len(fit)
    assert bundle.reader_revision == "resolved-revision" and bundle.reader_max_length == 128


def test_french_to_sql_with_oracle_trained_head_without_heuristic(monkeypatch):
    """Test mécanique sur une question : n'est pas une mesure de généralisation linguistique."""
    import sqlite3
    import zlib
    import torch
    from app.compilers.sql import SQLCompiler
    from app.core.compiler import compile_grammar
    from app.core.decision.heuristic import HeuristicDecisionModel
    from app.core.decision.oracle import label_question
    from app.core.decision.reader_train import Encoded, library_env, set_loss
    from app.core.generator import run_derivation
    from app.core.nodes import normalize_ast
    from app.core.providers.registry import Context
    from app.core.transition import TransitionEngine

    def forbidden(*args, **kwargs):
        raise AssertionError("aucune décision heuristique attendue")

    monkeypatch.setattr(HeuristicDecisionModel, "select", forbidden)
    env = library_env()
    question = "Combien d'ouvrages ?"
    grammar_text = S.example_grammar("relational_input")
    gold = {"op": "Aggregate", "args": [{"op": "Scan", "args": ["Books"]}, {"op": "Count", "args": ["*"]}]}
    ctx, oracle = label_question(S.pipeline(), question, env.schema, env.values, date(2026, 12, 2),
                                grammar_text, gold=gold, budget=100)
    assert oracle.found

    class TinyReader:
        def tokens(self, text):
            return np.random.default_rng(zlib.crc32(text.encode())).normal(size=(3, 12)).astype(np.float32)

        def pooled(self, texts):
            return np.stack([self.tokens(t).mean(0) for t in texts])

    reader = TinyReader()
    features = R.StepFeatures(ctx)
    steps = [{"texts": [R.option_text(s.state, a) for a in s.actions],
              "sym": features(s.state, s.actions), "good": s.good} for s in oracle.decisions()]
    data = Encoded([{"question": question, "steps": steps}], reader)
    batch = data.batch(list(range(len(data.rows))))
    torch.manual_seed(4)
    head = R.ReaderHead(12, 16, dropout=0)
    opt = torch.optim.Adam(head.parameters(), lr=0.01)
    for _ in range(60):
        opt.zero_grad()
        loss = set_loss(head(*batch[:5]), batch[5])
        loss.backward()
        opt.step()
    head.eval()
    bundle = R.ReaderBundle(head, R.Calibration(), "tiny", None, np.zeros((0, 12), np.float32), {})
    model = R.ReaderDecisionModel(bundle, reader, ctx, greedy=True)
    engine = TransitionEngine(Context({"schema": env.schema, "input": ctx}), 16, 200)
    grammar = compile_grammar(grammar_text).require_ok()
    state, _, _ = run_derivation(engine, grammar, model)
    query = SQLCompiler().compile(normalize_ast(grammar.grammar, state.tree()), env.schema)
    db = sqlite3.connect(":memory:")
    try:
        db.execute("CREATE TABLE Books (id INTEGER)")
        db.executemany("INSERT INTO Books VALUES (?)", [(1,), (2,), (3,)])
        assert db.execute(query.text, query.params).fetchall() == [(3,)]
    finally:
        db.close()


needs_model = pytest.mark.skipif(not R.available()[0], reason="modèle lecteur Liquid non entraîné ou transformers absent")


@needs_model
def test_liquid_model_answers_like_the_heuristic_on_simple_questions():
    for q in ("Combien de clients ?", "Quels produits coûtent moins de 10 euros ?",
              "Combien de commandes par statut ?"):
        h, l = ask(q), ask(q, model="liquid")
        assert l["status"] == "answered", (q, l["warnings"])
        assert l["result"]["rows"] == h["result"]["rows"]
        assert all(len(d.get("probabilities") or [1]) >= 1 for d in l["decisions"])


@needs_model
def test_abstention_when_conformal_set_keeps_several_options(monkeypatch):
    bundle, _ = R.load_bundle()
    monkeypatch.setattr(bundle, "calibration", R.Calibration(temperature=bundle.calibration.temperature, qhat=1.0))
    r = ask("Quels clients habitent à Lyon ?", model="liquid")
    assert r["status"] == "partial" and not r["reliable"]
    assert any(a["kind"] == "abstain" and len(a["options"]) >= 2 for a in r["ambiguities"])
    assert r["warnings"][0].startswith("Le modèle de décision hésite") and r["clarification"]
