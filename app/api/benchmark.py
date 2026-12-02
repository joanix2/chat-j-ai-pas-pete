"""Onglet Benchmark : datasets, moteurs, campagnes (lancement / interruption / progression), runs, erreurs, exports.

Toutes les statistiques renvoyées sont lues dans les fichiers des runs réellement exécutés (`data/experiments/runs`).
"""
from __future__ import annotations

import csv
import io
import json
from collections import Counter
from typing import Any

from fastapi import APIRouter, Body, HTTPException, Query
from fastapi.responses import PlainTextResponse, Response

from ..benchmarks import runner as R
from ..benchmarks.datasets import get_dataset, list_datasets
from ..benchmarks.engines import describe_engines
from ..core.decision.jobs import JOBS

router = APIRouter(tags=["benchmark"])

LIGHT = ("id", "db_id", "question", "hardness", "tier", "status", "category", "exec", "exact", "test_suite",
         "valid_dsl", "ms", "n_decisions", "divergence")


@router.get("/api/benchmark/datasets")
def datasets() -> list[dict[str, Any]]:
    return list_datasets()


@router.get("/api/benchmark/datasets/{name}/{split}")
def dataset_split(name: str, split: str) -> dict[str, Any]:
    """Composition d'un split : bases, difficulté, couverture du DSL (niveaux et bloqueurs). Rien n'est exclu."""
    try:
        ds = get_dataset(name)
        rows = ds.examples(split)
    except (ValueError, FileNotFoundError, KeyError) as e:
        raise HTTPException(404, str(e)) from e
    return {"dataset": name, "split": split, "n": len(rows),
            "db_ids": dict(sorted(Counter(r.db_id for r in rows).items())),
            "hardness": dict(Counter(r.hardness for r in rows)),
            "tiers": dict(Counter(str(r.coverage_tier) for r in rows)),
            "supported_tiers": sorted(R.SUPPORTED_TIERS),
            "blockers": dict(Counter(b for r in rows for b in r.blockers).most_common())}


@router.get("/api/benchmark/engines")
def engines() -> list[dict[str, Any]]:
    return describe_engines()


@router.post("/api/benchmark/runs")
def start_run(config: dict[str, Any] = Body(...)) -> dict[str, Any]:
    try:
        cfg = R.RunConfig.from_dict(config)
        n = len(R.select_examples(cfg))
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(400, str(e)) from e
    if n == 0:
        raise HTTPException(400, "aucun exemple ne correspond à la sélection")
    from datetime import datetime, timezone
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + f"-{cfg.dataset}-{cfg.split}-{cfg.engine}"
    job = JOBS.submit("benchmark", lambda job: R.Runner(cfg, job.update).run(run_id), {**config, "run_id": run_id})
    return {"job_id": job.id, "run_id": run_id, "n_examples": n}


@router.get("/api/benchmark/runs")
def runs() -> list[dict[str, Any]]:
    return R.list_runs()


def _load(run_id: str) -> dict[str, Any]:
    try:
        return R.load_run(run_id)
    except FileNotFoundError as e:
        raise HTTPException(404, f"run inconnu : {run_id}") from e


def _records(run_id: str) -> list[dict[str, Any]]:
    try:
        return R.load_records(run_id)
    except FileNotFoundError as e:
        raise HTTPException(404, f"run inconnu : {run_id}") from e


@router.get("/api/benchmark/runs/{run_id}")
def run(run_id: str) -> dict[str, Any]:
    out = _load(run_id)
    if out["summary"] is None:  # run en cours : résumé calculé sur les exemples déjà écrits
        recs = _records(run_id)
        out["summary"] = R.summarize(recs, {**out["meta"], "status": out["meta"].get("status")}) if recs else None
    return out


@router.delete("/api/benchmark/runs/{run_id}")
def delete_run(run_id: str) -> dict[str, Any]:
    import shutil
    _load(run_id)
    shutil.rmtree(R.runs_dir() / run_id)
    return {"deleted": run_id}


def _match(r: dict[str, Any], f: dict[str, Any]) -> bool:
    for k in ("category", "hardness", "tier", "db_id", "status"):
        if f.get(k) and str(r.get(k)) not in f[k].split(","):
            return False
    if f.get("correct") in ("true", "false") and bool(r.get("exec")) != (f["correct"] == "true"):
        return False
    if f.get("reference") and (r.get("reference") or {}).get("status") != f["reference"]:
        return False
    q = (f.get("q") or "").lower()
    return not q or q in r["question"].lower() or q in (r.get("gold_sql") or "").lower() \
        or q in (r.get("pred_sql") or "").lower()


@router.get("/api/benchmark/runs/{run_id}/records")
def records(run_id: str, category: str = "", hardness: str = "", tier: str = "", db_id: str = "", status: str = "",
            correct: str = "", reference: str = "", q: str = "", offset: int = 0,
            limit: int = Query(100, le=1000)) -> dict[str, Any]:
    f = locals()
    rows = [r for r in _records(run_id) if _match(r, f)]
    light = [{**{k: r.get(k) for k in LIGHT}, "reference": (r.get("reference") or {}).get("status"),
              "transition_accuracy": (r.get("reference") or {}).get("accuracy"), "index": i}
             for i, r in enumerate(rows)]
    return {"total": len(rows), "rows": light[offset:offset + limit]}


@router.get("/api/benchmark/runs/{run_id}/example")
def example(run_id: str, id: str) -> dict[str, Any]:
    for r in _records(run_id):
        if r["id"] == id:
            return r
    raise HTTPException(404, f"exemple inconnu : {id}")


CSV_FIELDS = ("id", "db_id", "hardness", "tier", "question", "status", "category", "exec", "exact", "test_suite",
              "valid_dsl", "ms", "n_decisions", "divergence", "reference_status", "transition_accuracy", "gold_sql",
              "pred_sql", "blockers")


@router.get("/api/benchmark/runs/{run_id}/export.{fmt}")
def export(run_id: str, fmt: str) -> Response:
    recs = _records(run_id)
    if fmt == "json":
        body = json.dumps({**_load(run_id), "records": recs}, ensure_ascii=False, indent=1)
        return Response(body, media_type="application/json",
                        headers={"Content-Disposition": f'attachment; filename="{run_id}.json"'})
    if fmt == "csv":
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(CSV_FIELDS)
        for r in recs:
            ref = r.get("reference") or {}
            row = {**r, "reference_status": ref.get("status"), "transition_accuracy": ref.get("accuracy"),
                   "blockers": ";".join(r.get("blockers") or [])}
            w.writerow([row.get(k) for k in CSV_FIELDS])
        return PlainTextResponse(buf.getvalue(), media_type="text/csv",
                                 headers={"Content-Disposition": f'attachment; filename="{run_id}.csv"'})
    raise HTTPException(400, "format : json ou csv")


@router.get("/api/benchmark/compare")
def compare(runs: str) -> dict[str, Any]:
    """Comparaison de runs : métriques côte à côte et, pour deux runs, exemples gagnés / perdus (mêmes identifiants)."""
    ids = [r for r in runs.split(",") if r]
    if not 1 <= len(ids) <= 6:
        raise HTTPException(400, "1 à 6 runs")
    loaded = {i: run(i) for i in ids}
    out: dict[str, Any] = {"runs": [{"run_id": i, "config": v["meta"]["config"], "code": v["meta"].get("code"),
                                     "summary": v["summary"]} for i, v in loaded.items()]}
    if len(ids) == 2:
        a, b = ({r["id"]: r for r in _records(i)} for i in ids)
        common = sorted(set(a) & set(b), key=lambda k: int(k.rsplit("/", 1)[1]) if k.rsplit("/", 1)[1].isdigit() else 0)
        gained = [k for k in common if not a[k]["exec"] and b[k]["exec"]]
        lost = [k for k in common if a[k]["exec"] and not b[k]["exec"]]

        def brief(k: str) -> dict[str, Any]:
            return {"id": k, "question": b[k]["question"], "hardness": b[k]["hardness"],
                    "before": a[k]["category"], "after": b[k]["category"]}
        out["diff"] = {"common": len(common), "gained": [brief(k) for k in gained], "lost": [brief(k) for k in lost],
                       "both_correct": sum(1 for k in common if a[k]["exec"] and b[k]["exec"])}
    return out
