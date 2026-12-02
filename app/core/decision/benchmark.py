"""Benchmark A–H : mêmes données, même moteur de transitions, seules les politiques de décision changent.

Protocole
- Enseignant : `HeuristicDecisionModel(greedy=True)` (NLP classique + règles). **Ce n'est pas une vérité terrain** : les
  métriques mesurent la fidélité à l'enseignant, et l'expérience A (l'enseignant lui-même) vaut 1.0 par construction.
- Splits : `train` / `val` (ecommerce, modèles de questions peu profonds), `test_unseen_schema` (schéma `library`, jamais
  vu à l'entraînement), `test_deeper` (ecommerce, modèles de questions plus profonds absents de l'entraînement).
- Métriques : exactitude d'action (teacher forcing), exactitude d'AST complet et de résultat SQL (génération libre
  gloutonne), taux de dérivations valides, paramètres, taille, latence CPU, mémoire, énergie (RAPL si lisible, sinon
  temps CPU du processus comme indicateur).
"""
from __future__ import annotations

import json
import os
import random
import tempfile
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from ...compilers.arithmetic import evaluate as eval_arithmetic
from ...compilers.arithmetic import is_arithmetic
from ...compilers.sql import SQLCompiler
from ...db.experimental import ExperimentalDatabase
from ...db.query import run_readonly
from ...db.seeder import seed_database
from ...schema.examples import ecommerce_schema, library_schema
from ...schema.model import Schema
from .dataset import Trace, TraceBuilder, ast_key
from .encoders import encoder_status, get_encoder
from .heuristic import HeuristicDecisionModel
from .learned import REGISTRY, NeuralDecisionModel, make_scorer
from .models import DecisionModel
from .neural import HAS_NCPS, HAS_TORCH, TrainConfig, accuracy, arch_status, pack, train_policy
from .questions import QuestionFactory
from .tabular import HAS_LIGHTGBM, TabularConfig, accuracy_tabular, train_tabular

EXPERIMENTS: dict[str, dict[str, Any]] = {
    "A": {"label": "NLP classique + heuristique (enseignant)", "kind": "heuristic", "encoder": "hashing"},
    "B": {"label": "NLP classique + LightGBM", "kind": "lightgbm", "encoder": "hashing"},
    "C": {"label": "Encodeur Liquid + MLP", "kind": "neural", "arch": "mlp", "encoder": "liquid"},
    "D": {"label": "Encodeur Liquid + GRU", "kind": "neural", "arch": "gru", "encoder": "liquid"},
    "E": {"label": "Encodeur Liquid + LSTM", "kind": "neural", "arch": "lstm", "encoder": "liquid"},
    "F": {"label": "Encodeur Liquid + CfC", "kind": "neural", "arch": "cfc", "encoder": "liquid"},
    "G": {"label": "Encodeur Liquid + LTC", "kind": "neural", "arch": "ltc", "encoder": "liquid"},
    "H": {"label": "Encodeur Liquid + petit Transformer", "kind": "neural", "arch": "transformer", "encoder": "liquid"},
}
CAVEATS = [
    "L'enseignant est une heuristique, pas une vérité terrain : les scores mesurent la fidélité à l'enseignant.",
    "Les jeux de données sont petits et synthétiques ; de petites différences ne sont pas significatives (une seule graine).",
    "Si l'encodeur Liquid est indisponible (paquet `transformers` ou modèle local absent), il est remplacé par l'encodeur "
    "à hachage : c'est indiqué par `encoder_used` et `encoder_warning` pour chaque expérience.",
    "L'énergie est lue via RAPL si le noyau l'autorise ; sinon seul le temps CPU du processus est rapporté (indicateur).",
]


@dataclass
class BenchConfig:
    n_train: int = 120
    n_val: int = 30
    n_deep: int = 30
    n_unseen: int = 40
    n_eval: int = 30  # questions évaluées en génération libre, par split
    epochs: int = 40
    hidden: int = 48
    layers: int = 1
    seed: int = 0
    encoder: str = "liquid"
    encoder_options: dict[str, Any] = field(default_factory=dict)
    experiments: list[str] = field(default_factory=lambda: list(EXPERIMENTS))

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "BenchConfig":
        d = d or {}
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        cfg = cls(**known)
        bounds = {"n_train": (8, 3000), "n_val": (4, 1000), "n_deep": (4, 1000), "n_unseen": (4, 1000),
                  "n_eval": (1, 500), "epochs": (1, 300), "hidden": (4, 512), "layers": (1, 6)}
        for k, (lo, hi) in bounds.items():
            if not lo <= getattr(cfg, k) <= hi:
                raise ValueError(f"{k} doit être compris entre {lo} et {hi}")
        bad = [e for e in cfg.experiments if e not in EXPERIMENTS]
        if bad or not cfg.experiments:
            raise ValueError(f"expériences inconnues : {bad or 'aucune'} (choix : {', '.join(EXPERIMENTS)})")
        return cfg


# -- mesures ----------------------------------------------------------------------------------------------------
def rss_mb() -> float:
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20
    except OSError:
        return 0.0


class EnergyMeter:
    PATH = Path("/sys/class/powercap/intel-rapl:0/energy_uj")

    def __init__(self) -> None:
        try:
            self._read()
            self.rapl = True
        except (OSError, ValueError):
            self.rapl = False

    def _read(self) -> float:
        return float(self.PATH.read_text())

    def start(self) -> None:
        self._cpu = time.process_time()
        self._e = self._read() if self.rapl else 0.0

    def stop(self) -> dict[str, Any]:
        cpu = time.process_time() - self._cpu
        if self.rapl:
            return {"cpu_seconds": round(cpu, 4), "energy_j": round((self._read() - self._e) / 1e6, 4),
                    "energy_source": "rapl (paquet CPU entier)"}
        return {"cpu_seconds": round(cpu, 4), "energy_j": None, "energy_source": "temps CPU du processus (indicateur)"}


class Timed(DecisionModel):
    """Enveloppe qui mesure la latence de chaque décision."""

    name = "timed"

    def __init__(self, inner: DecisionModel, sink: list[tuple[int, float]]):
        self.inner, self.sink = inner, sink

    def select(self, state: Any, available_actions: Sequence[Any]) -> Any:
        t0 = time.perf_counter()
        a = self.inner.select(state, available_actions)
        self.sink.append((len(available_actions), time.perf_counter() - t0))
        return a


# -- exécution SQL comparable ------------------------------------------------------------------------------------
class SchemaDatabases:
    """Une base SQLite synthétique, reproductible, par schéma (dans un répertoire temporaire)."""

    def __init__(self, seed: int = 0):
        self._tmp = tempfile.TemporaryDirectory(prefix="gp-bench-")
        self.seed = seed
        self.paths: dict[str, Path] = {}

    def path(self, schema: Schema) -> Path:
        if schema.name not in self.paths:
            p = Path(self._tmp.name) / f"{schema.name}.sqlite"
            db = ExperimentalDatabase(p)
            try:
                db.create_from_schema(schema)
                seed_database(db, schema, 25, seed=self.seed)
            finally:
                db.dispose()
            self.paths[schema.name] = p
        return self.paths[schema.name]

    def signature(self, ast: dict[str, Any] | None, schema: Schema) -> tuple | None:
        """Signature indépendante de l'ordre des lignes ; None si non compilable / non exécutable."""
        if not ast:
            return None
        try:
            if is_arithmetic(ast):
                return ("arith", json.dumps(eval_arithmetic(ast), sort_keys=True, default=str))
            q = SQLCompiler().compile(ast, schema)
            r = run_readonly(self.path(schema), q.text, q.params, max_rows=5000)
            return ("sql", tuple(sorted(json.dumps(row, default=str) for row in r["rows"])))
        except Exception:  # noqa: BLE001 - une requête invalide compte comme échec, jamais comme succès
            return None

    def close(self) -> None:
        self._tmp.cleanup()


# -- données ---------------------------------------------------------------------------------------------------
def build_data(cfg: BenchConfig, builder: TraceBuilder, progress: Callable[[str], None]) -> dict[str, Any]:
    from ...services import compile_and_run

    ecom, lib = ecommerce_schema(), library_schema()
    rng = random.Random(cfg.seed)
    shallow = QuestionFactory(ecom, cfg.seed).sample(cfg.n_train + cfg.n_val, deep=False)
    rng.shuffle(shallow)
    train_q, val_q = shallow[:cfg.n_train], shallow[cfg.n_train:]
    seen = {q.text for q in shallow}
    deep_q = [q for q in QuestionFactory(ecom, cfg.seed + 1).sample(cfg.n_deep * 2, deep=True)
              if q.text not in seen][:cfg.n_deep]
    unseen_q = QuestionFactory(lib, cfg.seed + 2).sample(cfg.n_unseen)
    plan = [("train", ecom, train_q), ("val", ecom, val_q), ("test_deeper", ecom, deep_q),
            ("test_unseen_schema", lib, unseen_q)]
    splits: dict[str, list[Trace]] = {}
    skipped: list[dict[str, Any]] = []
    for name, schema, qs in plan:
        progress(f"traces {name} ({len(qs)} questions)")
        ts = builder.build_many([(q.text, q.template, q.deep) for q in qs], schema, name, compile_and_run)
        splits[name] = ts.traces
        skipped += ts.skipped
    if not splits["train"]:
        raise ValueError("aucune trace d'entraînement exploitable")
    return {"splits": splits, "skipped": skipped, "schemas": {ecom.name: ecom, lib.name: lib}}


def split_stats(splits: dict[str, list[Trace]]) -> dict[str, Any]:
    out = {}
    for k, ts in splits.items():
        d = [t.ast_depth for t in ts]
        out[k] = {"questions": len(ts), "steps": sum(t.steps for t in ts),
                  "mean_ast_depth": round(float(np.mean(d)), 2) if d else None, "max_ast_depth": max(d) if d else None,
                  "schemas": sorted({t.schema for t in ts})}
    return out


def retarget(traces: Sequence[Trace], encoder: Any) -> list[Trace]:
    return [replace(t, z=np.asarray(encoder.encode(t.context), dtype=np.float32)) for t in traces]


# -- évaluation ------------------------------------------------------------------------------------------------
def teacher_forced(kind: str, trained: Any, traces: Sequence[Trace]) -> dict[str, Any] | None:
    if not traces or kind == "heuristic":
        return None
    if kind == "neural":
        import torch

        hit = steps = chit = csteps = 0
        with torch.no_grad():
            for i in range(0, len(traces), 32):
                a = accuracy(trained.model, pack(traces[i:i + 32], 10**6))
                hit += round(a["action_accuracy"] * a["steps"])
                chit += round(a["choice_accuracy"] * a["choice_steps"])
                steps += a["steps"]
                csteps += a["choice_steps"]
        return {"action_accuracy": hit / max(steps, 1), "choice_accuracy": chit / max(csteps, 1), "steps": steps,
                "choice_steps": csteps}
    return accuracy_tabular(trained, traces)


def free_run(builder: TraceBuilder, make_model: Callable[[dict[str, Any]], DecisionModel], traces: Sequence[Trace],
             schemas: dict[str, Schema], dbs: SchemaDatabases, teacher_sig: dict[tuple[str, str], Any],
             timings: list[tuple[int, float]], question_times: list[float]) -> dict[str, Any]:
    n = valid = exact = sql_ok = 0
    for t in traces:
        schema = schemas[t.schema]
        n += 1
        t0 = time.perf_counter()
        try:
            gen, _ = builder.derive(schema, t.context, lambda seed, c=t.context: Timed(make_model(c), timings), seed=1)
        except Exception:  # noqa: BLE001 - dérivation impossible = non valide
            question_times.append(time.perf_counter() - t0)
            continue
        question_times.append(time.perf_counter() - t0)
        if not gen.ast:
            continue
        valid += 1
        exact += ast_key(gen.ast) == t.ast_key
        sig = dbs.signature(gen.ast, schema)
        sql_ok += sig is not None and sig == teacher_sig[(t.schema, t.question)]
    return {"questions": n, "valid_rate": valid / max(n, 1), "exact_ast": exact / max(n, 1),
            "sql_result_accuracy": sql_ok / max(n, 1)}


def _percentile(xs: list[float], p: float) -> float | None:
    return float(np.percentile(xs, p)) if xs else None


def run_experiment(key: str, spec: dict[str, Any], cfg: BenchConfig, data: dict[str, Any], builder: TraceBuilder,
                   dbs: SchemaDatabases, teacher_sig: dict[tuple[str, str], Any], run_id: str) -> dict[str, Any]:
    kind, arch = spec["kind"], spec.get("arch")
    res: dict[str, Any] = {"id": key, "label": spec["label"], "kind": kind, "arch": arch, "status": "ok",
                           "encoder_requested": cfg.encoder if spec["encoder"] == "liquid" else spec["encoder"]}
    status = arch_status()
    if kind == "neural" and not status[arch]["available"]:
        return {**res, "status": "skipped", "reason": status[arch]["reason"]}
    if kind == "lightgbm" and not HAS_LIGHTGBM:
        return {**res, "status": "skipped", "reason": "paquet lightgbm absent"}
    splits = data["splits"]
    schemas = data["schemas"]
    encoder, warn = get_encoder(res["encoder_requested"], **cfg.encoder_options)
    res.update({"encoder_used": getattr(encoder, "name", "hashing"), "encoder_warning": warn})
    t0 = time.perf_counter()
    if res["encoder_used"] != "hashing":
        splits = {k: retarget(v, encoder) for k, v in splits.items()}
    encode_s = time.perf_counter() - t0

    trained: Any = None
    scorer: Any = None
    if kind == "heuristic":
        res.update({"params": 0, "size_bytes": 0, "train_seconds": 0.0})
        make_model = lambda ctx: HeuristicDecisionModel(ctx, seed=1, greedy=True)  # noqa: E731
    else:
        if kind == "neural":
            trained = train_policy(splits["train"], splits["val"],
                                   TrainConfig(arch=arch, hidden=cfg.hidden, layers=cfg.layers, epochs=cfg.epochs,
                                               seed=cfg.seed, heads=4 if cfg.hidden % 4 == 0 else 1),
                                   encoder=res["encoder_used"])
            res["best_epoch"] = trained.best_epoch
        else:
            trained = train_tabular(splits["train"], TabularConfig(kind=kind, seed=cfg.seed), res["encoder_used"])
        scorer = make_scorer(trained)
        res.update({"params": scorer.param_count(), "size_bytes": scorer.size_bytes(),
                    "train_seconds": trained.train_seconds})
        REGISTRY.register(f"{run_id}-{key}", trained, {"label": spec["label"], "kind": trained.kind, "arch": arch or kind,
                                                       "encoder": res["encoder_used"], "params": res["params"],
                                                       "source": "benchmark", "experiment": key})
        res["model_id"] = f"{run_id}-{key}"
        make_model = lambda ctx: NeuralDecisionModel(scorer, ctx, encoder, greedy=True)  # noqa: E731

    metrics: dict[str, Any] = {}
    for name in ("train", "val", "test_unseen_schema", "test_deeper"):
        metrics[name] = {"teacher_forced": teacher_forced(kind if kind != "lightgbm" else "tabular", trained,
                                                          splits[name])}
    timings: list[tuple[int, float]] = []
    qtimes: list[float] = []
    import_torch = HAS_TORCH and kind == "neural"
    prev_threads = None
    if import_torch:
        import torch

        prev_threads = torch.get_num_threads()
        torch.set_num_threads(1)  # latence CPU « mono-fil », reproductible
    meter, rss0 = EnergyMeter(), rss_mb()
    meter.start()
    try:
        for name in ("val", "test_unseen_schema", "test_deeper"):
            metrics[name]["free_run"] = free_run(builder, make_model, splits[name][:cfg.n_eval], schemas, dbs,
                                                 teacher_sig, timings, qtimes)
    finally:
        energy = meter.stop()
        if prev_threads:
            torch.set_num_threads(prev_threads)
    n_q = max(len(qtimes), 1)
    multi = [s for n, s in timings if n > 1]
    res.update({"metrics": metrics,
                "latency": {"decision_ms_mean": round(1000 * float(np.mean(multi)), 4) if multi else None,
                            "decision_ms_p95": round(1000 * _percentile(multi, 95), 4) if multi else None,
                            "decisions_with_choice": len(multi), "question_ms_mean": round(1000 * float(np.mean(qtimes)), 3)
                            if qtimes else None, "encoder_ms_per_question": round(1000 * encode_s / max(sum(
                                len(v) for v in splits.values()), 1), 3)},
                "memory": {"model_mb_fp32": round(res["size_bytes"] / 2**20, 4), "rss_delta_mb": round(rss_mb() - rss0, 2)},
                "energy": {**energy, "cpu_ms_per_question": round(1000 * energy["cpu_seconds"] / n_q, 3),
                           "joules_per_question": round(energy["energy_j"] / n_q, 5) if energy["energy_j"] is not None
                           else None}})
    return res


def run_benchmark(cfg: BenchConfig, run_id: str, update: Callable[[float | None, str | None], None]) -> dict[str, Any]:
    t_start = time.perf_counter()
    builder = TraceBuilder()
    update(0.02, "construction des traces enseignantes")
    data = build_data(cfg, builder, lambda m: update(None, m))
    dbs = SchemaDatabases(cfg.seed)
    try:
        schemas = data["schemas"]
        update(0.2, "résultats de référence de l'enseignant")
        teacher_sig = {}
        for name in ("val", "test_unseen_schema", "test_deeper"):
            for t in data["splits"][name][:cfg.n_eval]:
                teacher_sig[(t.schema, t.question)] = dbs.signature(t.ast, schemas[t.schema])
        results = []
        for i, key in enumerate(cfg.experiments):
            update(0.25 + 0.7 * i / len(cfg.experiments), f"expérience {key} : {EXPERIMENTS[key]['label']}")
            try:
                results.append(run_experiment(key, EXPERIMENTS[key], cfg, data, builder, dbs, teacher_sig, run_id))
            except Exception as e:  # noqa: BLE001 - une expérience en échec ne fait pas échouer les autres
                from .jobs import Cancelled

                if isinstance(e, Cancelled):
                    raise
                results.append({"id": key, "label": EXPERIMENTS[key]["label"], "status": "error",
                                "reason": f"{type(e).__name__}: {str(e)[:200]}"})
    finally:
        dbs.close()
    return {"run_id": run_id, "config": asdict(cfg), "teacher": "HeuristicDecisionModel(greedy=True)",
            "data": {"splits": split_stats(data["splits"]), "skipped": data["skipped"][:20],
                     "skipped_count": len(data["skipped"])},
            "capabilities": {"torch": HAS_TORCH, "ncps": HAS_NCPS, "lightgbm": HAS_LIGHTGBM,
                             "encoders": encoder_status()},
            "experiments": results, "caveats": CAVEATS, "elapsed_s": round(time.perf_counter() - t_start, 2)}
