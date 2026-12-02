"""Représentation intermédiaire commune à tous les datasets Text-to-SQL.

Un adaptateur de dataset (Spider, BIRD, Dr.Spider, MultiSpider…) ne fait que produire des `Example` et, pour chaque
base, un `Schema` UML et le chemin de la base SQLite. Tout le reste (couverture du DSL, exécution, évaluation, interface)
ne connaît que ces objets.

Les champs gold (`gold_sql`, `hardness`, `coverage`) ne sont jamais transmis au pipeline : il ne reçoit que la question,
le schéma et la base.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from ...schema.model import Schema


@dataclass
class Example:
    id: str                 # identifiant stable : <dataset>/<split>/<index>
    dataset: str
    split: str
    index: int
    db_id: str
    question: str
    language: str           # en | fr | …
    gold_sql: str
    hardness: str = ""      # easy | medium | hard | extra (Spider), simple | moderate | challenging (BIRD)
    coverage_tier: str | None = None   # niveau DSL minimal capable d'exprimer le gold (voir sql_coverage)
    blockers: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Dataset(Protocol):
    name: str
    language: str

    @property
    def available(self) -> bool: ...

    def splits(self) -> list[str]: ...

    def examples(self, split: str) -> list[Example]: ...

    def schema(self, db_id: str) -> Schema: ...

    def database(self, db_id: str) -> Path: ...

    def describe(self) -> dict[str, Any]: ...
