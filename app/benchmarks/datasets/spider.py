"""Adaptateur Spider 1.0 (Yu et al., 2018) — https://github.com/taoyds/spider

Disposition attendue (archive officielle `spider_data.zip`, extraite par `scripts/fetch_spider.sh`) :

    <external_dir>/spider/{dev.json, tables.json, dev_gold.sql, train_spider.json?, database/<db_id>/<db_id>.sqlite}
    <external_dir>/test-suite-sql-eval/   (évaluateur officiel, https://github.com/taoyds/test-suite-sql-eval)

La difficulté (easy/medium/hard/extra) est calculée par l'évaluateur officiel, jamais réimplémentée. Chaque exemple
porte aussi son niveau de couverture DSL (`sql_coverage.tier`) : aucun exemple n'est exclu, ceux que le DSL ne peut pas
exprimer restent dans les runs et comptent comme échecs, avec leurs bloqueurs.
"""
from __future__ import annotations

import json
import sys
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Any

from ...schema.model import Schema
from .. import sql_coverage
from .ir import Example
from .sqlite_schema import ColumnHint, SchemaHints, import_sqlite

SPLIT_FILES = {"dev": ("dev.json", "dev_gold.sql"), "train": ("train_spider.json", "train_gold.sql")}


@lru_cache(maxsize=1)
def official(evaluator_dir: str) -> Any:
    """Modules de l'évaluateur officiel (`evaluation`, `process_sql`, `exec_eval`), importés une fois."""
    if evaluator_dir not in sys.path:
        sys.path.insert(0, evaluator_dir)
    import evaluation  # type: ignore[import-not-found]
    import exec_eval  # type: ignore[import-not-found]
    import process_sql  # type: ignore[import-not-found]
    return type("Official", (), {"evaluation": evaluation, "process_sql": process_sql, "exec_eval": exec_eval})


class SpiderDataset:
    name = "spider"
    language = "en"

    def __init__(self, root: Path, evaluator: Path):
        self.root = root
        self.evaluator = evaluator

    @property
    def available(self) -> bool:
        return (self.root / "tables.json").is_file() and (self.root / "dev.json").is_file()

    def splits(self) -> list[str]:
        return [s for s, (q, _) in SPLIT_FILES.items() if (self.root / q).is_file()]

    @cached_property
    def tables(self) -> dict[str, dict[str, Any]]:
        return {t["db_id"]: t for t in json.loads((self.root / "tables.json").read_text())}

    def database(self, db_id: str) -> Path:
        path = self.root / "database" / db_id / f"{db_id}.sqlite"
        if not path.is_file():
            raise FileNotFoundError(f"base Spider absente : {path}")
        return path

    def hints(self, db_id: str) -> SchemaHints:
        t = self.tables[db_id]
        names = t["table_names_original"]
        h = SchemaHints(table_display={o.lower(): n for o, n in zip(names, t["table_names"])})
        for (ti, col), (_, nat), ty in zip(t["column_names_original"], t["column_names"], t["column_types"]):
            if ti >= 0:
                h.columns[(names[ti].lower(), col.lower())] = ColumnHint(display_name=nat, logical_type=ty)
        cols = t["column_names_original"]
        for pk in t["primary_keys"]:
            for i in (pk if isinstance(pk, list) else [pk]):
                h.primary_keys.add((names[cols[i][0]], cols[i][1]))
        h.foreign_keys = [(names[cols[a][0]], cols[a][1], names[cols[b][0]], cols[b][1]) for a, b in t["foreign_keys"]]
        return h

    def schema(self, db_id: str) -> Schema:
        return import_sqlite(self.database(db_id), db_id, self.hints(db_id),
                             description=f"Spider 1.0 — base « {db_id} » (schéma importé de tables.json + SQLite)")

    def examples(self, split: str) -> list[Example]:
        return list(self._examples(split))

    @lru_cache(maxsize=4)
    def _examples(self, split: str) -> tuple[Example, ...]:
        qfile, _ = SPLIT_FILES[split]
        raw = json.loads((self.root / qfile).read_text())
        off = official(str(self.evaluator))
        ev = off.evaluation.Evaluator()
        schemas: dict[str, Any] = {}
        out = []
        for i, r in enumerate(raw):
            db = r["db_id"]
            if db not in schemas:
                schemas[db] = off.process_sql.Schema(off.process_sql.get_schema(str(self.database(db))))
            try:
                hardness = ev.eval_hardness(off.process_sql.get_sql(schemas[db], r["query"]))
            except Exception:  # noqa: BLE001 - le parseur officiel refuse quelques requêtes : on le dit
                hardness = "unparsed"
            feats = sql_coverage.analyze(r["query"], self.tables[db])
            tier = sql_coverage.tier(feats)
            out.append(Example(id=f"spider/{split}/{i}", dataset="spider", split=split, index=i, db_id=db,
                               question=r["question"], language="en", gold_sql=r["query"], hardness=hardness,
                               coverage_tier=tier, blockers=feats.blockers))
        return tuple(out)

    def describe(self) -> dict[str, Any]:
        if not self.available:
            return {"name": self.name, "available": False, "root": str(self.root)}
        return {"name": self.name, "available": True, "root": str(self.root), "language": self.language,
                "splits": {s: len(json.loads((self.root / SPLIT_FILES[s][0]).read_text())) for s in self.splits()},
                "databases": len(self.tables), "official_evaluator": (self.evaluator / "evaluation.py").is_file(),
                "source": "https://github.com/taoyds/spider"}
