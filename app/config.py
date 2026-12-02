"""Configuration centralisée (variables d'environnement `GP_*`), lue une seule fois au démarrage.

| Variable              | Défaut                       | Rôle                                                          |
|-----------------------|------------------------------|---------------------------------------------------------------|
| `GP_DATA_DIR`         | `<racine>/data`              | documents, bases SQLite par schéma, modèles entraînés         |
| `GP_BENCHMARK_DIR`    | `<racine>/neurosymbolic_benchmark` | corpus du benchmark neuro-symbolique (facultatif)       |
| `GP_EXTERNAL_DIR`     | `<racine>/external_benchmarks` | datasets scientifiques (Spider, BIRD…) et évaluateurs officiels |
| `GP_REFERENCE_DATE`   | date du jour                 | date de référence des expressions relatives (« le mois dernier ») |
| `GP_TIMEZONE`         | `Europe/Paris`               | fuseau horaire des dates                                      |
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    benchmark_dir: Path
    external_dir: Path = ROOT / "external_benchmarks"
    examples_dir: Path = ROOT / "examples"
    fixed_reference_date: date | None = None
    timezone: str = "Europe/Paris"
    default_schema: str = "ecommerce"
    # grammaires essayées par le pipeline commun (chat), dans l'ordre ; fichiers de `examples/`
    question_grammars: tuple[str, ...] = ("relational_input", "arithmetic_input")
    max_depth: int = 16  # Distinct(Project(Filter(Join(Join(...))))) dépasse 12 niveaux
    max_nodes: int = 200
    candidate_limit: int = 200
    max_backtracks: int = 300
    result_rows: int = 500  # lignes renvoyées au plus par une exécution (la pagination est côté client)
    seed_rows: int = 20  # lignes générées par table à la création d'une base
    extra: dict[str, str] = field(default_factory=dict)

    @property
    def databases_dir(self) -> Path:
        return self.data_dir / "databases"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def experiments_dir(self) -> Path:
        return self.data_dir / "experiments"

    @property
    def store_path(self) -> Path:
        return self.data_dir / "playground.sqlite"

    def reference_date(self) -> date:
        """Date de référence des expressions temporelles relatives : fixée par configuration, sinon aujourd'hui."""
        return self.fixed_reference_date or date.today()


def load_settings() -> Settings:
    ref = os.environ.get("GP_REFERENCE_DATE")
    return Settings(
        data_dir=Path(os.environ.get("GP_DATA_DIR", ROOT / "data")),
        benchmark_dir=Path(os.environ.get("GP_BENCHMARK_DIR", ROOT / "neurosymbolic_benchmark")),
        external_dir=Path(os.environ.get("GP_EXTERNAL_DIR", ROOT / "external_benchmarks")),
        fixed_reference_date=date.fromisoformat(ref) if ref else None,
        timezone=os.environ.get("GP_TIMEZONE", "Europe/Paris"),
    )


settings = load_settings()
