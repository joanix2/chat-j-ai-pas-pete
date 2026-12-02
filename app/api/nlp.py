"""API NLP : analyse locale de la question, indépendante du moteur de transition."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, Field

from ..core.nlp.models import STEP_NAMES, NLPConfig
from ..services import analyze_question, nlp_config, pipeline, resolve_schema, set_nlp_config

router = APIRouter(prefix="/api/nlp", tags=["nlp"])

PREDEFINED_QUESTIONS = [
    "Combien fait 1 + 2 ?",
    "Combien fait vingt-deux plus trois ?",
    "Combien fait 2 + 2 ?",
    "Quels clients habitent à Bordeaux ?",
    "Quelles commandes dépassent cinq cents euros ?",
    "Quel était le montant moyen des commandes le mois dernier ?",
    "Affiche les comand de plus de 250 € depuis janvier.",
    "Quels produits pèsent plus de deux kilogrammes ?",
]


class NLPRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    config: NLPConfig | None = Field(None, description="Configuration ; défaut : configuration enregistrée")
    schema_: dict[str, Any] | None = Field(None, alias="schema", description="Schéma ; défaut : schéma courant")
    use_database_values: bool = Field(True, description="Lie les valeurs textuelles de la base")

    model_config = {"populate_by_name": True}


def _run(req: NLPRequest):
    return analyze_question(req.text, req.config, resolve_schema(req.schema_), req.use_database_values)


@router.post("/analyze")
def analyze(req: NLPRequest) -> dict[str, Any]:
    """Analyse complète : jetons, entités, corrections, candidats, liens de schéma, contexte, trace des 15 étapes."""
    return _run(req).model_dump(mode="json")


@router.post("/normalize")
def normalize(req: NLPRequest) -> dict[str, Any]:
    a = _run(req)
    return {"original": a.original, "normalized": a.normalized, "working": a.working, "language": a.language,
            "language_detected": a.language_detected, "tokens": [t.model_dump() for t in a.tokens],
            "protected": [p.model_dump() for p in a.protected],
            "corrections": [c.model_dump() for c in a.corrections],
            "trace": [t.model_dump(mode="json") for t in a.trace if t.name in STEP_NAMES[:6]]}


@router.post("/extract")
def extract(req: NLPRequest) -> dict[str, Any]:
    a = _run(req)
    return {"original": a.original, "working": a.working, "reference_date": a.reference_date.isoformat(),
            "entities": [e.model_dump() for e in a.entities],
            "candidates": [c.model_dump(mode="json") for c in a.candidates], "unrecognized": a.unrecognized,
            "by_type": a.context.get("by_type", {})}


@router.post("/link-schema")
def link_schema(req: NLPRequest) -> dict[str, Any]:
    a = _run(req)
    c = a.context
    return {"schema_links": [link.model_dump(mode="json") for link in a.schema_links],
            "tables": c.get("tables", []), "attributes": c.get("attributes", []), "concepts": c.get("concepts", []),
            "values": c.get("values", [])}


@router.post("/context")
def context(req: NLPRequest) -> dict[str, Any]:
    """Contexte symbolique JSON, consommé par les fournisseurs `@input.*`."""
    return _run(req).context


@router.get("/extractors")
def extractors() -> list[dict[str, Any]]:
    return pipeline().registry.describe()


@router.get("/steps")
def steps() -> list[str]:
    return list(STEP_NAMES)


@router.get("/questions")
def questions() -> list[str]:
    return PREDEFINED_QUESTIONS


@router.get("/config")
def get_config() -> dict[str, Any]:
    return nlp_config().model_dump(mode="json")


@router.put("/config")
def put_config(config: NLPConfig) -> dict[str, Any]:
    set_nlp_config(config)
    return config.model_dump(mode="json")
