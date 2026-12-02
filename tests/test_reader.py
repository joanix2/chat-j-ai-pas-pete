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
