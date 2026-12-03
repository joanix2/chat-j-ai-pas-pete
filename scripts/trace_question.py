"""Trace les décisions du pipeline (moteur heuristique) pour des questions de Spider dev données mot pour mot.

    PYTHONPATH=. python scripts/trace_question.py "What region is Kabul in?" ["autre question" ...]
"""
import sys
import tempfile
from pathlib import Path

from app.benchmarks import runner as R
from app.benchmarks.datasets import get_dataset

qs = sys.argv[1:]
ex = [e for e in get_dataset("spider").examples("dev") if e.question.strip() in qs]
run = R.Runner(R.RunConfig.from_dict({"engine": "heuristic", "ids": [e.id for e in ex], "official_report": False}))
envs: dict = {}
for e in ex:
    env = run._env(e.db_id, Path(tempfile.mkdtemp()), envs)
    rec = run.one(e, env)
    print("Q:", e.question, "| exec", rec["exec"], rec["status"], rec["category"])
    print("  P:", rec["pred_sql"])
    print("  G:", e.gold_sql)
    print("  W:", rec["warnings"][:4])
    for d in rec["decisions"]:
        if len(d.get("candidates", [])) > 1:
            print("   ", d["rule"], "->", d["selected"]["label"], "|",
                  [c.get("label") for c in d["candidates"][:5]])
