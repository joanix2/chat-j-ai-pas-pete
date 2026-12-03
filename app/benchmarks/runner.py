"""Campagnes expérimentales reproductibles : dataset × sous-ensemble × moteur de décision -> run versionné.

Un run est un dossier `data/experiments/runs/<run_id>/` :

    config.json      configuration complète + version du code (commit git, fichiers modifiés), grammaires (hash)
    records.jsonl    un enregistrement par exemple, écrit au fil de l'eau (un run interrompu reste lisible)
    summary.json     métriques agrégées (globales, par difficulté, par niveau de couverture, taxonomie d'erreurs)
    pred.txt gold.txt   fichiers au format de l'évaluateur officiel
    official.json    sortie de `evaluation.py` officiel (fait foi pour EX / EM publiés)

Aucun exemple n'est exclu : un exemple que le DSL ne peut pas exprimer est exécuté comme les autres, compte dans le
dénominateur et reçoit la catégorie `unsupported_by_dsl` s'il échoue.

Protocole : `dev` sert au développement (analyse d'erreurs, hypothèses) ; `test` est réservé à l'évaluation finale et
exige `final=True` (consigné dans la configuration). Ne jamais lire les erreurs du test pour modifier le système.

CLI :  python -m app.benchmarks.runner --dataset spider --split dev --engine heuristic [--limit 100] [--test-suite]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import shutil
import statistics
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ..config import ROOT, settings
from ..core.nlp.models import NLPConfig
from ..core.pipeline import Environment, PipelineOptions, QuestionPipeline
from ..db.experimental import ExperimentalDatabase
from . import sql_compare
from .datasets import Example, get_dataset
from .engines import ENGINES, engine_options

SUPPORTED_TIERS = {"current"}  # niveaux exprimables par la grammaire d'origine (voir sql_coverage)


def supported_tiers(grammar_texts: list[str]) -> set[str]:
    """Niveaux de couverture (sql_coverage) que les grammaires utilisées peuvent exprimer, déduits de leurs
    étiquettes AST : `-> Sort` et `-> Limit` ajoutent le niveau `sort_limit`."""
    tiers = set(SUPPORTED_TIERS)
    text = "\n".join(grammar_texts)
    if "-> Sort" in text and "-> Limit" in text:
        tiers.add("sort_limit")
    return tiers


@dataclass
class RunConfig:
    dataset: str = "spider"
    split: str = "dev"
    engine: str = "heuristic"
    engine_params: dict[str, Any] = field(default_factory=dict)
    limit: int = 0
    offset: int = 0
    stride: int = 1                # un exemple sur `stride` (sous-échantillon déterministe, toutes difficultés)
    db_ids: list[str] = field(default_factory=list)
    hardness: list[str] = field(default_factory=list)
    tiers: list[str] = field(default_factory=list)
    ids: list[str] = field(default_factory=list)
    grammars: list[str] = field(default_factory=lambda: ["relational_input"])
    value_sample: int = 5000       # valeurs textuelles distinctes lues par colonne (liaison « Kabul » -> city.Name)
    test_suite: bool = False       # Test Suite Accuracy (nécessite les bases distillées)
    official_report: bool = True
    oracle: bool = False           # trajectoires de référence (Transition Accuracy, première divergence)
    oracle_budget: int = 3000      # dérivations complètes explorées au plus par exemple
    final: bool = False            # autorise le split de test (évaluation finale)
    hypothesis: str = ""           # hypothèse expérimentale testée par ce run
    notes: str = ""
    seed: int = 0

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "RunConfig":
        d = d or {}
        cfg = cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
        if cfg.engine not in ENGINES:
            raise ValueError(f"moteur inconnu : {cfg.engine} (disponibles : {', '.join(ENGINES)})")
        if cfg.split == "test" and not cfg.final:
            raise ValueError("le split de test est réservé à l'évaluation finale (final=true)")
        if cfg.limit < 0 or cfg.offset < 0:
            raise ValueError("limit et offset doivent être >= 0")
        return cfg


def for_evaluation(sql: str | None) -> str | None:
    """SQL soumis aux évaluateurs officiels : alias de projection retirés (`COUNT(*) AS count_all` -> `COUNT(*)`).

    Le parseur officiel de Spider (`process_sql`) ne lit pas les alias de colonnes et classerait faux en Exact Match
    une requête correcte ; le résultat d'exécution est inchangé. Le SQL brut du moteur reste dans `pred_sql_raw`.
    """
    if not sql:
        return sql
    import sqlglot
    from sqlglot import exp
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:  # noqa: BLE001 - SQL non analysable : soumis tel quel
        return sql
    for sel in tree.find_all(exp.Select):
        sel.set("expressions", [e.this if isinstance(e, exp.Alias) else e for e in sel.expressions])
    return tree.sql(dialect="sqlite")


def _git() -> dict[str, Any]:
    def run(*a: str) -> str:
        try:
            return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:  # noqa: BLE001
            return ""
    h = hashlib.sha256()
    for f in sorted([*ROOT.joinpath("app").rglob("*.py"), *ROOT.joinpath("examples").glob("*.bnf")]):
        h.update(f.relative_to(ROOT).as_posix().encode())
        h.update(f.read_bytes())
    return {"commit": run("rev-parse", "HEAD"), "dirty": [l[3:] for l in run("status", "--porcelain").splitlines()],
            "tree_hash": h.hexdigest()[:16], "root": str(ROOT)}


def _rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


def runs_dir() -> Path:
    d = settings.experiments_dir / "runs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def select_examples(cfg: RunConfig) -> list[Example]:
    ds = get_dataset(cfg.dataset)
    if not ds.available:
        raise FileNotFoundError(f"dataset {cfg.dataset} absent (voir scripts/fetch_spider.sh)")
    rows = ds.examples(cfg.split)
    rows = [e for e in rows if (not cfg.db_ids or e.db_id in cfg.db_ids) and (not cfg.hardness or e.hardness in cfg.hardness)
            and (not cfg.tiers or e.coverage_tier in cfg.tiers) and (not cfg.ids or e.id in cfg.ids)]
    rows = rows[cfg.offset:][::max(1, cfg.stride)]
    return rows[:cfg.limit] if cfg.limit else rows


class Runner:
    def __init__(self, cfg: RunConfig, progress: Callable[[float | None, str | None], None] | None = None):
        from ..services import example_grammar, pipeline
        self.cfg = cfg
        self.progress = progress or (lambda p, m: None)
        self.ds = get_dataset(cfg.dataset)
        self.qp = QuestionPipeline(pipeline())
        self.grammars = [(g, example_grammar(g)) for g in cfg.grammars]
        self.engine = ENGINES[cfg.engine]
        self.tiers = supported_tiers([t for _, t in self.grammars])
        from .official_eval import scorer
        self.scorer = scorer(str(self.ds.root), str(self.ds.evaluator))  # type: ignore[attr-defined]

    def _env(self, db_id: str, tmp: Path, cache: dict[str, Environment]) -> Environment:
        if db_id not in cache:
            schema = self.ds.schema(db_id)
            path = tmp / f"{db_id}.sqlite"
            shutil.copyfile(self.ds.database(db_id), path)
            db = ExperimentalDatabase(path)
            values: dict[str, list[Any]] = {}
            for e in schema.entities:
                for a in e.attributes:
                    if a.type == "TEXT" and not a.primary_key:
                        vals = db.sample_values(e.name, a.name, self.cfg.value_sample)
                        if vals:
                            values[f"{e.name}.{a.name}"] = vals
            from ..db.profiles import column_profiles
            cache[db_id] = Environment(schema, db, path, values, column_profiles(path, schema))
        return cache[db_id]

    def run(self, run_id: str | None = None) -> dict[str, Any]:
        cfg = self.cfg
        examples = select_examples(cfg)
        if not examples:
            raise ValueError("aucun exemple ne correspond à la sélection")
        run_id = run_id or (datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + f"-{cfg.dataset}-{cfg.split}-{cfg.engine}")
        out = runs_dir() / run_id
        out.mkdir(parents=True, exist_ok=False)
        grammar_hash = {g: hashlib.sha256(t.encode()).hexdigest()[:12] for g, t in self.grammars}
        meta = {"run_id": run_id, "config": asdict(cfg), "code": _git(), "grammar_hash": grammar_hash,
                "engine": {"name": cfg.engine, **self.engine.describe()}, "n_examples": len(examples),
                "supported_tiers": sorted(self.tiers),
                "started": datetime.now(timezone.utc).isoformat(), "status": "running"}
        (out / "config.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
        records: list[dict[str, Any]] = []
        t0 = time.perf_counter()
        status = "done"
        with tempfile.TemporaryDirectory(prefix="gp-run-") as tmp, (out / "records.jsonl").open("w") as fh:
            envs: dict[str, Environment] = {}
            try:
                for i, ex in enumerate(examples):
                    self.progress(i / len(examples), f"{i + 1}/{len(examples)} {ex.id}")
                    rec = self.one(ex, self._env(ex.db_id, Path(tmp), envs))
                    records.append(rec)
                    fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                    fh.flush()
            except Exception as e:
                from ..core.decision.jobs import Cancelled
                status = "cancelled" if isinstance(e, Cancelled) else "error"
                meta["error"] = f"{type(e).__name__}: {e}"
                if status == "error":
                    raise
            finally:
                for env in envs.values():
                    env.database.dispose()
                meta.update(status=status, finished=datetime.now(timezone.utc).isoformat(),
                            elapsed_s=round(time.perf_counter() - t0, 2), max_rss_mb=_rss_mb(),
                            n_done=len(records))
                (out / "config.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
                (out / "pred.txt").write_text("".join((r["pred_sql"] or "SELECT").replace("\n", " ") + "\n"
                                                      for r in records))
                (out / "gold.txt").write_text("".join(f"{r['gold_sql']}\t{r['db_id']}\n" for r in records))
                summary = summarize(records, meta)
                (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
        if status == "done" and cfg.official_report and cfg.dataset == "spider" and records:
            self.progress(0.99, "évaluateur officiel")
            from .official_eval import official_report
            rep = official_report(out, self.ds.root, self.ds.evaluator)  # type: ignore[attr-defined]
            (out / "official.json").write_text(json.dumps(rep, indent=1))
            summary["official"] = rep["table"]
            (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
        return {"run_id": run_id, "summary": summary}

    def reference(self, ex: Example, env: Environment, trajectory: list[str]) -> dict[str, Any]:
        """Oracle par exécution (voir `reference.py`) sur la même analyse que le pipeline (déterministe)."""
        from ..core.pipeline import _compiled
        from . import reference as R
        t = time.perf_counter()
        analysis = self.qp.analyze(ex.question, env, NLPConfig(language=ex.language))
        gname, gtext = self.grammars[0]
        status, res = R.reference(analysis.context, env.schema, env.database, _compiled(gtext).require_ok(),
                                  ex.gold_sql, env.db_path, settings.max_depth, settings.max_nodes,
                                  self.cfg.oracle_budget)
        out: dict[str, Any] = {"status": status, "ms": round((time.perf_counter() - t) * 1000, 1)}
        if res is not None:
            out.update(leaves=res.leaves, accepted=res.accepted)
            if res.found:
                out.update(R.compare(trajectory, res))
        return out

    def one(self, ex: Example, env: Environment) -> dict[str, Any]:
        cfg = self.cfg
        opts = PipelineOptions(grammars=self.grammars, nlp_config=NLPConfig(language=ex.language), seed=cfg.seed,
                               max_rows=500, max_depth=settings.max_depth, max_nodes=settings.max_nodes,
                               max_backtracks=settings.max_backtracks, **engine_options(cfg.engine, cfg.engine_params))
        rec: dict[str, Any] = {"id": ex.id, "db_id": ex.db_id, "question": ex.question, "hardness": ex.hardness,
                               "tier": ex.coverage_tier, "blockers": ex.blockers, "gold_sql": ex.gold_sql}
        from ..core.decision.factory import _SCORERS
        tokens0 = sum(getattr(x, "tokens", 0) for x in _SCORERS.values())
        t = time.perf_counter()
        try:
            r = self.engine.answer(self.qp, ex.question, env, opts)
            error = None
        except Exception as e:  # noqa: BLE001 - l'exemple échoue, avec sa raison
            r, error = {}, f"{type(e).__name__}: {e}"
        rec["ms"] = round((time.perf_counter() - t) * 1000, 2)
        prog = r.get("program") or {}
        raw = prog.get("sql_inlined") if prog.get("target") == "sql" else r.get("raw_sql")
        pred = for_evaluation(raw)
        rec.update(status=r.get("status", "error"), error=error, pred_sql=pred, pred_sql_raw=raw, dsl=prog.get("dsl"),
                   steps={s["step"]: s["ms"] for s in r.get("pipeline", [])},
                   decisions=[{"rule": d.get("rule"), "selected": d.get("selected"),
                               "candidates": (d.get("candidates") or [])[:8]} for d in r.get("decisions", [])],
                   n_decisions=len(r.get("decisions", [])),
                   tokens=r.get("tokens") or sum(getattr(x, "tokens", 0) for x in _SCORERS.values()) - tokens0,
                   warnings=r.get("warnings", [])[:6])
        exec_error = any("exécution impossible" in w for w in r.get("warnings", []))
        rec["valid_dsl"] = pred is not None
        rec["exec"] = self.scorer.exec_match(ex.db_id, pred or "", ex.gold_sql)
        rec["exact"], rec["partial"] = self.scorer.exact_match(ex.db_id, pred or "", ex.gold_sql)
        rec["test_suite"] = self.scorer.exec_match(ex.db_id, pred or "", ex.gold_sql, test_suite=True) \
            if cfg.test_suite else None
        if cfg.oracle:
            rec["reference"] = self.reference(ex, env, r.get("trajectory") or [])
        gf, pf = sql_compare.facts(ex.gold_sql), sql_compare.facts(pred or "")
        summ = r.get("analysis_summary") or {}
        links = {s.lower() for s in summ.get("tables", []) + summ.get("attributes", [])}
        rec["linking"] = sql_compare.linking(links, gf)
        rec["linked"] = sorted(links)
        rec["gold_facts"], rec["pred_facts"] = gf.view(), pf.view()
        rec["divergence"] = sql_compare.first_divergence(pf, gf) if pred else None
        rec["category"] = sql_compare.categorize(
            tier_supported=ex.coverage_tier in self.tiers, has_program=pred is not None, exec_error=exec_error,
            correct=bool(rec["exec"]), pred=pf, gold=gf)
        return rec


def _rate(xs: list[Any]) -> dict[str, Any] | None:
    xs = [x for x in xs if x is not None]
    return {"value": round(sum(map(bool, xs)) / len(xs), 4), "n": len(xs)} if xs else None


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(q * len(xs)))], 2)


def block(rs: list[dict[str, Any]]) -> dict[str, Any]:
    ms = [r["ms"] for r in rs]
    rec = [r["linking"]["recall"] for r in rs if r["linking"]["recall"] is not None]
    return {"n": len(rs), "execution": _rate([r["exec"] for r in rs]), "exact": _rate([r["exact"] for r in rs]),
            "test_suite": _rate([r["test_suite"] for r in rs]), "valid_dsl": _rate([r["valid_dsl"] for r in rs]),
            "answered": _rate([r["status"] == "answered" for r in rs]),
            "answered_correct": _rate([r["exec"] for r in rs if r["status"] == "answered"]),
            "linking_recall": round(statistics.mean(rec), 4) if rec else None,
            "latency_ms": {"mean": round(statistics.mean(ms), 2) if ms else None, "p50": _pct(ms, .5),
                           "p95": _pct(ms, .95), "p99": _pct(ms, .99)},
            "reference": _reference_block(rs),
            "decisions_mean": round(statistics.mean(r["n_decisions"] for r in rs), 2) if rs else None,
            "tokens_mean": round(statistics.mean(r.get("tokens") or 0 for r in rs), 2) if rs else None}


def _reference_block(rs: list[dict[str, Any]]) -> dict[str, Any] | None:
    refs = [r["reference"] for r in rs if r.get("reference")]
    if not refs:
        return None
    st = Counter(x["status"] for x in refs)
    dec = sum(x.get("decisions", 0) for x in refs)
    cor = sum(x.get("correct", 0) for x in refs)
    reach = [r for r in rs if (r.get("reference") or {}).get("status") == "reachable"]
    return {"status": dict(st), "transition_accuracy": round(cor / dec, 4) if dec else None, "decisions": dec,
            "reachable_rate": round(st.get("reachable", 0) / len(refs), 4),
            "execution_when_reachable": _rate([r["exec"] for r in reach]),
            "oracle_ms_mean": round(statistics.mean(x["ms"] for x in refs), 1)}


def summarize(records: list[dict[str, Any]], meta: dict[str, Any]) -> dict[str, Any]:
    by: dict[str, dict[str, list]] = {"hardness": defaultdict(list), "tier": defaultdict(list),
                                      "db_id": defaultdict(list)}
    for r in records:
        for k in by:
            by[k][str(r[k])].append(r)
    cats = Counter(r["category"] for r in records)
    tiers = set(meta.get("supported_tiers") or SUPPORTED_TIERS)
    supported = [r for r in records if r["tier"] in tiers]
    return {"run_id": meta["run_id"], "engine": meta["config"]["engine"], "dataset": meta["config"]["dataset"],
            "split": meta["config"]["split"], "status": meta["status"], "n": len(records),
            "supported_tiers": sorted(tiers),
            "all": block(records), "dsl_supported_subset": block(supported),
            "baseline_subset": block([r for r in records if r["tier"] in SUPPORTED_TIERS]),
            "by_hardness": {k: block(v) for k, v in sorted(by["hardness"].items())},
            "by_tier": {k: block(v) for k, v in sorted(by["tier"].items())},
            "by_db": {k: block(v) for k, v in sorted(by["db_id"].items())},
            "categories": dict(cats.most_common()),
            "categories_by_hardness": {h: dict(Counter(r["category"] for r in v).most_common())
                                       for h, v in sorted(by["hardness"].items())},
            "status": dict(Counter(r["status"] for r in records)),
            "resources": {"max_rss_mb": meta.get("max_rss_mb"), "elapsed_s": meta.get("elapsed_s"),
                          "vram_mb": meta.get("vram_mb")}}


def resummarize(run_id: str, supported: list[str] | None = None) -> dict[str, Any]:
    """Recalcule catégories et résumé d'un run à partir de ses enregistrements (aucune réexécution). Sert quand la
    taxonomie évolue ou que les niveaux exprimables d'un run ont été mal déclarés ; consigné dans config.json."""
    d = runs_dir() / run_id
    meta = json.loads((d / "config.json").read_text())
    records = load_records(run_id)
    if supported is not None:
        meta["supported_tiers"] = sorted(supported)
    tiers = set(meta.get("supported_tiers") or SUPPORTED_TIERS)
    for r in records:
        gf, pf = sql_compare.facts(r["gold_sql"]), sql_compare.facts(r.get("pred_sql") or "")
        exec_error = any("exécution impossible" in w for w in r.get("warnings", []))
        r["category"] = sql_compare.categorize(tier_supported=r["tier"] in tiers, has_program=bool(r.get("pred_sql")),
                                               exec_error=exec_error, correct=bool(r["exec"]), pred=pf, gold=gf)
    meta.setdefault("resummarized", []).append(datetime.now(timezone.utc).isoformat())
    (d / "config.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    (d / "records.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in records))
    old = json.loads((d / "summary.json").read_text()) if (d / "summary.json").is_file() else {}
    summary = summarize(records, meta)
    if old.get("official"):
        summary["official"] = old["official"]
    (d / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    return summary


def list_runs() -> list[dict[str, Any]]:
    out = []
    for d in sorted(runs_dir().iterdir(), reverse=True):
        cfgp, sump = d / "config.json", d / "summary.json"
        if not cfgp.is_file():
            continue
        meta = json.loads(cfgp.read_text())
        s = json.loads(sump.read_text()) if sump.is_file() else {}
        out.append({"run_id": d.name, "status": meta.get("status"), "config": meta.get("config"),
                    "code": meta.get("code"), "started": meta.get("started"), "n": s.get("n", meta.get("n_done")),
                    "all": s.get("all"), "dsl_supported_subset": s.get("dsl_supported_subset"),
                    "official": s.get("official")})
    return out


def load_run(run_id: str) -> dict[str, Any]:
    d = runs_dir() / run_id
    if not d.is_dir() or "/" in run_id or ".." in run_id:
        raise FileNotFoundError(run_id)
    meta = json.loads((d / "config.json").read_text())
    summary = json.loads((d / "summary.json").read_text()) if (d / "summary.json").is_file() else None
    return {"meta": meta, "summary": summary}


def load_records(run_id: str) -> list[dict[str, Any]]:
    p = runs_dir() / run_id / "records.jsonl"
    if "/" in run_id or ".." in run_id or not p.is_file():
        raise FileNotFoundError(run_id)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Campagne Text-to-SQL reproductible")
    ap.add_argument("--dataset", default="spider")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--engine", default="heuristic", choices=list(ENGINES))
    ap.add_argument("--param", action="append", default=[], help="paramètre du moteur, clé=valeur (JSON)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1, help="un exemple sur k (sous-échantillon déterministe)")
    ap.add_argument("--db", action="append", default=[])
    ap.add_argument("--hardness", action="append", default=[])
    ap.add_argument("--tier", action="append", default=[])
    ap.add_argument("--test-suite", action="store_true")
    ap.add_argument("--oracle", action="store_true", help="trajectoires de référence (Transition Accuracy)")
    ap.add_argument("--oracle-budget", type=int, default=3000)
    ap.add_argument("--no-official", action="store_true")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--hypothesis", default="")
    ap.add_argument("--run-id")
    ap.add_argument("--resummarize", metavar="RUN_ID", help="recalcule catégories et résumé d'un run existant")
    ap.add_argument("--supported", action="append", help="avec --resummarize : niveaux exprimables du run")
    a = ap.parse_args(argv)
    if a.resummarize:
        s = resummarize(a.resummarize, a.supported)
        print(json.dumps({"categories": s["categories"], "supported_tiers": s["supported_tiers"]}, ensure_ascii=False))
        return
    params = {}
    for p in a.param:
        k, _, v = p.partition("=")
        try:
            params[k] = json.loads(v)
        except json.JSONDecodeError:
            params[k] = v
    cfg = RunConfig.from_dict({"dataset": a.dataset, "split": a.split, "engine": a.engine, "engine_params": params,
                               "limit": a.limit, "offset": a.offset, "stride": a.stride, "db_ids": a.db, "hardness": a.hardness,
                               "tiers": a.tier, "test_suite": a.test_suite,
                               "oracle": a.oracle, "oracle_budget": a.oracle_budget, "official_report": not a.no_official,
                               "final": a.final, "hypothesis": a.hypothesis})
    last = [0.0]

    def progress(p: float | None, m: str | None) -> None:
        if p is not None and p - last[0] >= 0.05:
            last[0] = p
            print(f"  {p * 100:5.1f} %  {m}", flush=True)
    res = Runner(cfg, progress).run(a.run_id)
    s = res["summary"]
    print(f"\nrun {res['run_id']} — {s['n']} exemples")
    for name, b in [("all", s["all"]), ("supported", s["dsl_supported_subset"]), *s["by_hardness"].items()]:
        ex = b["execution"]["value"] if b["execution"] else None
        em = b["exact"]["value"] if b["exact"] else None
        print(f"  {name:<10} n={b['n']:<5} EX={ex}  EM={em}  p50={b['latency_ms']['p50']}ms")
    print("  catégories :", s["categories"])
    if s.get("official"):
        print("  officiel :", json.dumps(s["official"]))


if __name__ == "__main__":
    main()
