"""Moteurs comparés par les campagnes. Tous passent par le pipeline commun (`QuestionPipeline.answer`), sauf les
baselines qui génèrent du SQL directement : elles exposent la même méthode `answer` et le même format de sortie.

Contrat d'un moteur de décision (niveau transition) : voir `app/core/decision/scoring.py` — il reçoit l'état
courant, la question, le contexte sémantique et les transitions autorisées, et renvoie un score par transition.
Le graphe de transitions garantit la validité structurelle quel que soit le moteur.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..core.decision.factory import MODEL_INFO
from ..core.pipeline import Environment, PipelineOptions, QuestionPipeline


@dataclass(frozen=True)
class PipelineEngine:
    """Moteur neuro-symbolique : un modèle de décision du registre (`factory.MODEL_NAMES`) dans le pipeline commun."""
    model: str
    label: str
    family: str
    defaults: tuple[tuple[str, Any], ...] = ()

    def describe(self) -> dict[str, Any]:
        return {"label": self.label, "family": self.family, "decision_model": self.model,
                "conditioned": MODEL_INFO.get(self.model, {}).get("conditioned", False),
                "defaults": dict(self.defaults)}

    def answer(self, qp: QuestionPipeline, question: str, env: Environment, opts: PipelineOptions) -> dict[str, Any]:
        return qp.answer(question, env, opts)


ENGINES: dict[str, Any] = {
    "heuristic": PipelineEngine("heuristic", "Règles syntaxiques et symboliques", "symbolic",
                                (("greedy", True), ("samples", 6))),
    "random": PipelineEngine("random", "Tirage uniforme (borne basse)", "control", (("greedy", False), ("samples", 0))),
    "embedding": PipelineEngine("embedding", "Embeddings préentraînés seuls (cosinus question / transition)",
                                "neural", (("greedy", True), ("samples", 0))),
    "llm": PipelineEngine("llm", "Contrôle : LLM génératif local, logits masqués (hors cible produit)", "control",
                          (("greedy", True), ("samples", 0))),
    "beam": PipelineEngine("heuristic", "Beam search symbolique (scores heuristiques)", "search",
                           (("beam", 4), ("samples", 0))),
    "llm_beam": PipelineEngine("llm", "Beam search guidé par le LLM masqué", "search", (("beam", 4), ("samples", 0))),
    "energy": PipelineEngine("energy", "Minimisation d'énergie par simulation des états futurs (JEPA)", "neural",
                             (("greedy", True), ("samples", 0))),
    # Modèles de décision (cible du projet) : encodeur gelé + tête de choix sur les transitions autorisées,
    # sans décodeur génératif. Têtes entraînées sur le corpus interne (autres schémas que Spider).
    "reader_liquid": PipelineEngine("liquid", "Lecteur gelé LFM2.5-Encoder-230M + tête de décision", "decision",
                                    (("greedy", True), ("samples", 0))),
    "reader_camembert": PipelineEngine("camembert", "Lecteur gelé CamemBERT-base + tête de décision", "decision",
                                       (("greedy", True), ("samples", 0))),
    "rules_reader_liquid": PipelineEngine("liquid", "Règles × lecteur Liquid (produit pondéré des distributions)",
                                          "hybrid", (("greedy", True), ("samples", 0), ("rules_weight", 1.0))),
    "liquidnet": PipelineEngine("liquidnet", "Réseau liquide conditionné par le schéma UML", "decision",
                                (("greedy", True), ("samples", 0))),
    "rules_liquidnet": PipelineEngine("liquidnet", "Règles × réseau liquide (produit pondéré des distributions)",
                                      "hybrid", (("greedy", True), ("samples", 0), ("rules_weight", 1.0))),
    "hybrid": PipelineEngine("hybrid", "Hybride : règles + embeddings (+ LLM si `parts`)", "hybrid",
                             (("greedy", True), ("samples", 6))),
}

from .baselines import LLMDirectSQL  # noqa: E402

ENGINES["llm_sql"] = LLMDirectSQL(constrained=False)
ENGINES["llm_sql_constrained"] = LLMDirectSQL(constrained=True)

_OPTION_KEYS = {"greedy", "samples", "neural_id", "weights", "beam", "engine_params"}


def engine_options(name: str, params: dict[str, Any]) -> dict[str, Any]:
    """Options du pipeline pour un moteur : valeurs par défaut du moteur, surchargées par `params`."""
    eng = ENGINES[name]
    defaults = dict(getattr(eng, "defaults", ()))
    opts = {"model": getattr(eng, "model", name), **{k: v for k, v in defaults.items() if k in _OPTION_KEYS}}
    opts.update({k: v for k, v in params.items() if k in _OPTION_KEYS})
    # le reste (défauts du moteur compris) va au moteur à scores (modèle GGUF, encodeur, poids des combinaisons…)
    rest = {k: v for k, v in {**defaults, **params}.items() if k not in _OPTION_KEYS}
    opts["engine_params"] = {**opts.get("engine_params", {}), **rest}
    return {k: v for k, v in opts.items() if k in _OPTION_KEYS | {"model"}}


def describe_engines() -> list[dict[str, Any]]:
    return [{"name": n, **e.describe()} for n, e in ENGINES.items()]
