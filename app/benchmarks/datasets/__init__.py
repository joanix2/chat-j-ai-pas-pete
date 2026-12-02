"""Registre des datasets scientifiques. Chaque adaptateur produit la représentation commune de `ir.py`."""
from __future__ import annotations

from typing import Any

from ...config import settings
from .ir import Dataset, Example

__all__ = ["Dataset", "Example", "get_dataset", "list_datasets"]

# Datasets prévus, dans l'ordre d'intégration. Seuls ceux qui ont un adaptateur sont utilisables.
PLANNED = {
    "spider": "Spider 1.0 — https://github.com/taoyds/spider",
    "multispider": "MultiSpider (fr…) — généralisation multilingue",
    "dr_spider": "Dr.Spider — robustesse aux perturbations",
    "spider_cg": "Spider-CG — généralisation compositionnelle",
    "bird": "BIRD — https://bird-bench.github.io/",
    "synsql": "SynSQL-2.5M — passage à l'échelle",
}


def get_dataset(name: str) -> Dataset:
    if name == "spider":
        from .spider import SpiderDataset
        return SpiderDataset(settings.external_dir / "spider", settings.external_dir / "test-suite-sql-eval")
    if name in PLANNED:
        raise ValueError(f"dataset « {name} » pas encore intégré")
    raise ValueError(f"dataset inconnu : {name}")


def list_datasets() -> list[dict[str, Any]]:
    out = []
    for name, label in PLANNED.items():
        try:
            out.append({**get_dataset(name).describe(), "label": label, "integrated": True})
        except ValueError:
            out.append({"name": name, "label": label, "integrated": False, "available": False})
    return out
