"""Métriques officielles de Spider, appelées exemple par exemple : aucune réimplémentation.

- **Execution Accuracy** (EX) : `exec_eval.eval_exec_match` sur la base d'origine (dossier à une seule base) ;
- **Test Suite Accuracy** (TS) : la même fonction sur le dossier des bases distillées du test suite
  (`test-suite-sql-eval/database/<db_id>/*.sqlite`), si elles ont été téléchargées ;
- **Exact Match** (EM) : `Evaluator.eval_exact_match` après les mêmes reconstructions que `evaluation.evaluate`
  (valeurs ignorées, colonnes de clés étrangères unifiées).

Le rapport global de `evaluation.py` est aussi produit par `official_report()` à partir des fichiers pred/gold : il fait
foi pour les chiffres publiés ; les scores par exemple servent à l'analyse d'erreurs.
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from contextlib import redirect_stdout
from functools import lru_cache
from pathlib import Path
from typing import Any

from .datasets.spider import official

EMPTY_SQL = {"except": None, "from": {"conds": [], "table_units": []}, "groupBy": [], "having": [], "intersect": None,
             "limit": None, "orderBy": [], "select": [False, []], "union": None, "where": []}


class SpiderScorer:
    def __init__(self, spider_dir: Path, evaluator_dir: Path):
        self.spider_dir, self.evaluator_dir = spider_dir, evaluator_dir
        self.off = official(str(evaluator_dir))
        self.evaluator = self.off.evaluation.Evaluator()
        self.kmaps = self.off.evaluation.build_foreign_key_map_from_json(str(spider_dir / "tables.json"))
        self._schemas: dict[str, Any] = {}

    def db_path(self, db_id: str) -> Path:
        return self.spider_dir / "database" / db_id / f"{db_id}.sqlite"

    def test_suite_dir(self, db_id: str) -> Path | None:
        d = self.evaluator_dir / "database" / db_id
        return d if d.is_dir() and len([p for p in d.iterdir() if p.suffix == ".sqlite"]) > 1 else None

    def _schema(self, db_id: str) -> Any:
        if db_id not in self._schemas:
            ps = self.off.process_sql
            self._schemas[db_id] = ps.Schema(ps.get_schema(str(self.db_path(db_id))))
        return self._schemas[db_id]

    @staticmethod
    def _quiet(fn: Any, *a: Any, **k: Any) -> Any:
        with redirect_stdout(io.StringIO()):
            return fn(*a, **k)

    def exec_match(self, db_id: str, pred: str, gold: str, test_suite: bool = False) -> bool | None:
        """EX (base d'origine) ou TS (bases distillées). None si le test suite n'est pas disponible."""
        if test_suite:
            d = self.test_suite_dir(db_id)
            if d is None:
                return None
            db = str(d / f"{db_id}.sqlite")
        else:
            db = str(self.db_path(db_id))
        if not pred:
            return False
        try:
            return bool(self._quiet(self.off.exec_eval.eval_exec_match, db=db, p_str=pred.replace("value", "1"),
                                    g_str=gold, plug_value=False, keep_distinct=False,
                                    progress_bar_for_each_datapoint=False))
        except Exception:  # noqa: BLE001 - une prédiction qui fait planter l'évaluateur est fausse
            return False

    def exact_match(self, db_id: str, pred: str, gold: str) -> tuple[bool, dict[str, float]]:
        ev, ps = self.off.evaluation, self.off.process_sql
        schema = self._schema(db_id)
        g_sql = ps.get_sql(schema, gold)
        try:
            p_sql = ps.get_sql(schema, pred) if pred else EMPTY_SQL
        except Exception:  # noqa: BLE001 - comportement officiel : SQL vide
            p_sql = json.loads(json.dumps(EMPTY_SQL))
        kmap = self.kmaps[db_id]
        g_sql = ev.rebuild_sql_col(ev.build_valid_col_units(g_sql["from"]["table_units"], schema),
                                   ev.rebuild_sql_val(g_sql), kmap)
        p_sql = ev.rebuild_sql_col(ev.build_valid_col_units(p_sql["from"]["table_units"], schema),
                                   ev.rebuild_sql_val(p_sql), kmap)
        score = self.evaluator.eval_exact_match(p_sql, g_sql)
        partial = {k: v["f1"] for k, v in self.evaluator.partial_scores.items()}
        return bool(score), partial


def official_report(run_dir: Path, spider_dir: Path, evaluator_dir: Path, test_suite: bool = False) -> dict[str, Any]:
    """Lance `evaluation.py` officiel sur pred.txt / gold.txt du run ; renvoie le texte et le tableau analysé."""
    db_dir = (evaluator_dir / "database") if test_suite else (spider_dir / "database")
    cmd = [sys.executable, "-W", "ignore", "evaluation.py", "--gold", str(run_dir / "gold.txt"),
           "--pred", str(run_dir / "pred.txt"), "--db", str(db_dir), "--table", str(spider_dir / "tables.json"),
           "--etype", "all"]
    env = {**os.environ, "PYTHONWARNINGS": "ignore"}
    proc = subprocess.run(cmd, cwd=evaluator_dir, capture_output=True, text=True, env=env, timeout=3600)
    text = proc.stdout
    table: dict[str, dict[str, float]] = {}
    header: list[str] = []
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "easy" and "medium" in parts:
            header = parts
        elif header and parts[0] in ("count", "execution", "exact") and len(parts) >= len(header) + 1:
            key = "exact" if parts[0] == "exact" else parts[0]
            vals = parts[-len(header):]
            if key not in table:  # première occurrence = tableau principal
                table[key] = {h: float(v) for h, v in zip(header, vals)}
    return {"command": " ".join(cmd), "returncode": proc.returncode, "table": table,
            "stdout_tail": text[-4000:], "stderr_tail": proc.stderr[-2000:], "test_suite": test_suite}


@lru_cache(maxsize=2)
def scorer(spider_dir: str, evaluator_dir: str) -> SpiderScorer:
    return SpiderScorer(Path(spider_dir), Path(evaluator_dir))
