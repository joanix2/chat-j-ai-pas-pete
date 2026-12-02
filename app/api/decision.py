"""Onglet Décision : modèles de décision, entraînement, estimation de taille, benchmarks et tâches longues.

- `/api/decision/models` : modèles interchangeables (Random, Weighted, Heuristic, Manual, Neural) et leur disponibilité ;
- `/api/decision/train` : entraîne une politique à pointeur (MLP/GRU/LSTM/CfC/LTC/Transformer) sur des traces de
  l'enseignant heuristique construites pour le schéma actif ;
- `/api/decision/playground` : expériences A–H (comparaison des architectures, données synthétiques internes) ;
- `/api/decision/corpus/*` : benchmark externe `neurosymbolic_benchmark/` (résultats exécutés, aucune métrique inventée) ;
- `/api/jobs/*` : suivi et annulation des tâches longues.
"""
from __future__ import annotations

import random
import time
from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, Field

from ..benchmarks.corpus import Corpus
from ..config import settings
from ..core.decision import estimator
from ..core.decision.benchmark import EXPERIMENTS, BenchConfig, run_benchmark
from ..core.decision.encoders import encoder_status as decision_encoder_status
from ..core.decision.encoders import get_encoder
from ..core.decision.factory import describe_models
from ..core.decision.jobs import JOBS
from ..core.decision.learned import REGISTRY
from ..core.decision.neural import ARCHS, arch_status
from ..services import compile_and_run, example_grammar, http_error, pipeline, workspace

router = APIRouter(tags=["décision"])


def _job_or_404(job_id: str):
    job = JOBS.get(job_id)
    if job is None:
        raise http_error(404, f"tâche inconnue : {job_id}")
    return job


# -- modèles ---------------------------------------------------------------------------------------------------
@router.get("/api/decision/models")
def models() -> dict[str, Any]:
    return {"models": describe_models(), "architectures": arch_status(), "encoders": decision_encoder_status(),
            "experiments": {k: v["label"] for k, v in EXPERIMENTS.items()}}


@router.delete("/api/decision/models/{model_id}")
def delete_model(model_id: str) -> dict[str, Any]:
    if not REGISTRY.delete(model_id):
        raise http_error(404, f"modèle inconnu : {model_id}")
    return {"deleted": model_id}


@router.get("/api/decision/estimate")
def estimate(arch: str = "gru", hidden: int = 64, layers: int = 1, encoder: str | None = None) -> dict[str, Any]:
    """Taille d'une tête de décision (et, si `encoder` est un préréglage Liquid, du système complet)."""
    try:
        return estimator.estimate(arch, hidden, layers, encoder=encoder or None)
    except (ValueError, RuntimeError) as e:
        raise http_error(422, str(e)) from None


@router.get("/api/decision/estimate/table")
def estimate_table(hidden: str = "32,64,128", layers: str = "1,2") -> dict[str, Any]:
    try:
        hs = [int(x) for x in hidden.split(",") if x.strip()]
        ls = [int(x) for x in layers.split(",") if x.strip()]
    except ValueError:
        raise http_error(422, "listes d'entiers attendues (ex. 32,64,128)") from None
    if not hs or not ls or len(hs) * len(ls) > 40 or min(hs + ls) < 1 or max(hs) > 1024 or max(ls) > 6:
        raise http_error(422, "au plus 40 combinaisons, hidden <= 1024, layers <= 6")
    return {"rows": estimator.table(hs, ls)}


# -- entraînement sur le schéma actif ---------------------------------------------------------------------------
class TrainRequest(BaseModel):
    arch: str = Field("gru", description=f"Architecture : {', '.join(ARCHS)}")
    hidden: int = Field(48, ge=4, le=512)
    layers: int = Field(1, ge=1, le=6)
    epochs: int = Field(30, ge=1, le=300)
    n_questions: int = Field(120, ge=8, le=3000, description="Questions synthétiques (80 % entraînement, 20 % validation)")
    encoder: str = Field("hashing", description="hashing | liquid (repli signalé si indisponible)")
    seed: int = Field(0, ge=0)


def _train_job(req: TrainRequest, schema_name: str):
    from ..core.decision.benchmark import retarget
    from ..core.decision.dataset import TraceBuilder
    from ..core.decision.neural import TrainConfig, train_policy
    from ..core.decision.questions import QuestionFactory

    def run(job) -> dict[str, Any]:
        schema = workspace().get_schema(schema_name)
        job.update(0.02, f"questions synthétiques pour {schema.name}")
        qs = QuestionFactory(schema, req.seed).sample(req.n_questions, deep=False)
        random.Random(req.seed).shuffle(qs)
        builder = TraceBuilder(max_depth=settings.max_depth, max_nodes=settings.max_nodes)
        traces, skipped = [], []
        for i, q in enumerate(qs):
            if i % 10 == 0:
                job.update(0.05 + 0.35 * i / len(qs), f"traces enseignantes {i}/{len(qs)}")
            ts = builder.build_many([(q.text, q.template, q.deep)], schema, "train", compile_and_run)
            traces += ts.traces
            skipped += ts.skipped
        if len(traces) < 4:
            raise ValueError(f"trop peu de traces exploitables ({len(traces)}) ; {len(skipped)} questions écartées")
        encoder_used, warning = "hashing", None
        if req.encoder != "hashing":
            enc, warning = get_encoder(req.encoder)
            encoder_used = getattr(enc, "name", "hashing")
            if encoder_used != "hashing":
                traces = retarget(traces, enc)
        cut = max(1, int(len(traces) * 0.8))
        train, val = traces[:cut], traces[cut:]
        cfg = TrainConfig(arch=req.arch, hidden=req.hidden, layers=req.layers, epochs=req.epochs, seed=req.seed,
                          heads=4 if req.hidden % 4 == 0 else 1)

        def progress(epoch: int, total: int, row: dict[str, float]) -> None:
            job.update(0.4 + 0.58 * epoch / total, f"époque {epoch}/{total} : " +
                       ", ".join(f"{k}={v}" for k, v in row.items() if k != "epoch"))

        trained = train_policy(train, val or None, cfg, encoder=encoder_used, progress=progress)
        model_id = f"{req.arch}-{schema.name}-{time.strftime('%Y%m%d-%H%M%S')}"
        meta = {"label": f"{req.arch.upper()} h={req.hidden} ({schema.name})", "kind": "neural", "arch": req.arch,
                "encoder": encoder_used, "params": trained.params, "source": "entraînement", "schema": schema.name,
                "train_traces": len(train), "val_traces": len(val), "best_epoch": trained.best_epoch}
        REGISTRY.register(model_id, trained, meta)
        return {"model_id": model_id, **meta, "history": trained.history, "train_seconds": trained.train_seconds,
                "skipped": skipped[:20], "skipped_count": len(skipped), "encoder_warning": warning,
                "caveat": "Cible = trajectoires de l'enseignant heuristique sur des questions synthétiques : "
                          "l'exactitude mesure la fidélité à l'enseignant, pas une vérité terrain."}
    return run


@router.post("/api/decision/train")
def train(req: TrainRequest) -> dict[str, Any]:
    status = arch_status().get(req.arch)
    if status is None:
        raise http_error(422, f"architecture inconnue : {req.arch}")
    if not status["available"]:
        raise http_error(422, f"architecture indisponible : {status['reason']}")
    job = JOBS.submit("train", _train_job(req, workspace().active), req.model_dump())
    return job.to_dict()


# -- Decision Playground : expériences A–H ------------------------------------------------------------------------
@router.post("/api/decision/playground")
def playground(config: dict[str, Any] | None = None) -> dict[str, Any]:
    try:
        cfg = BenchConfig.from_dict(config)
    except (TypeError, ValueError) as e:
        raise http_error(422, str(e)) from None
    job = JOBS.submit("playground", lambda job: run_benchmark(cfg, job.id, job.update), config or {})
    return job.to_dict()


# -- benchmark externe ------------------------------------------------------------------------------------------
def _corpus() -> Corpus:
    return Corpus(settings.benchmark_dir)


@router.get("/api/decision/corpus")
def corpus_summary() -> dict[str, Any]:
    return _corpus().summary()


@router.post("/api/decision/corpus/evaluate")
def corpus_evaluate(config: dict[str, Any] | None = None) -> dict[str, Any]:
    from ..benchmarks.evaluate import CorpusEvaluator, EvalConfig

    corpus = _corpus()
    if not corpus.available:
        raise http_error(404, f"corpus introuvable dans {corpus.root} (variable GP_BENCHMARK_DIR)")
    try:
        cfg = EvalConfig.from_dict(config)
    except (TypeError, ValueError) as e:
        raise http_error(422, str(e)) from None
    evaluator = CorpusEvaluator(corpus, pipeline(), example_grammar)
    job = JOBS.submit("corpus", lambda job: evaluator.run(cfg, job.update), config or {})
    return job.to_dict()


class ImportRequest(BaseModel):
    schemas: list[str] = Field(min_length=1)
    activate: str | None = Field(None, description="Domaine à activer après import")


@router.post("/api/decision/corpus/import")
def corpus_import(req: ImportRequest) -> dict[str, Any]:
    """Copie des domaines du corpus (schéma + base SQLite) dans l'espace de travail, pour le chat et l'exploration."""
    corpus = _corpus()
    if not corpus.available:
        raise http_error(404, f"corpus introuvable dans {corpus.root}")
    unknown = [s for s in req.schemas if s not in corpus.raw_schemas]
    if unknown:
        raise http_error(422, f"domaines inconnus : {', '.join(unknown)}")
    ws = workspace()
    for sid in req.schemas:
        ws.import_database(corpus.schema(sid), corpus.database(sid), activate=(sid == req.activate))
    return {"imported": req.schemas, "active": ws.active, "schemas": ws.schema_names()}


# -- tâches -----------------------------------------------------------------------------------------------------
@router.get("/api/jobs")
def jobs() -> list[dict[str, Any]]:
    return JOBS.list()


@router.get("/api/jobs/{job_id}")
def job(job_id: str) -> dict[str, Any]:
    return _job_or_404(job_id).to_dict()


@router.post("/api/jobs/{job_id}/cancel")
def cancel(job_id: str) -> dict[str, Any]:
    _job_or_404(job_id)
    return {"cancelled": JOBS.cancel(job_id)}
