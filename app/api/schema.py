"""Schéma conceptuel : lecture, validation, enregistrement, migration vers la base d'expérimentation."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from ..db.experimental import DatabaseError
from ..schema.examples import ecommerce_schema
from ..schema.migrations import apply_migration, plan_migration
from ..schema.model import Schema
from ..services import http_error, resolve_schema, workspace

router = APIRouter(prefix="/api/schema", tags=["schéma"])


def _parse(raw: dict[str, Any]) -> Schema:
    return resolve_schema(raw)


def _out(schema: Schema) -> dict[str, Any]:
    return {"schema": schema.model_dump(mode="json"),
            "diagnostics": [d.model_dump() for d in schema.validate_schema()]}


@router.get("")
def get_schema() -> dict[str, Any]:
    return _out(workspace().schema)


@router.post("/validate")
def validate(raw: dict[str, Any]) -> dict[str, Any]:
    return _out(_parse(raw))


@router.put("")
def save(raw: dict[str, Any]) -> dict[str, Any]:
    schema = _parse(raw)
    out = _out(schema)
    if schema.has_errors():
        raise http_error(422, "Le schéma contient des erreurs", diagnostics=out["diagnostics"])
    workspace().set_schema(schema)
    return out


@router.post("/reset")
def reset() -> dict[str, Any]:
    workspace().set_schema(ecommerce_schema())
    return _out(workspace().schema)


@router.post("/migration/plan")
def migration_plan(raw: dict[str, Any] | None = None) -> dict[str, Any]:
    ws = workspace()
    ws.db  # noqa: B018 - crée la base si nécessaire
    target = _parse(raw) if raw else ws.schema
    return plan_migration(ws.db_path, target).to_dict()


@router.post("/migration/apply")
def migration_apply(raw: dict[str, Any] | None = None, allow_destructive: bool = False) -> dict[str, Any]:
    ws = workspace()
    ws.db  # noqa: B018
    target = _parse(raw) if raw else ws.schema
    plan = plan_migration(ws.db_path, target)
    if plan.destructive and not allow_destructive:
        raise http_error(409, "Migration destructive : confirmation requise (allow_destructive=true)",
                         plan=plan.to_dict())
    try:
        with ws.lock:
            ws.db.dispose()
            ws._db = None  # noqa: SLF001 - la base est rouverte après migration
            plan, executed = apply_migration(ws.db_path, target)
    except DatabaseError as e:
        raise http_error(422, str(e)) from None
    return {"plan": plan.to_dict(), "executed": executed}


@router.post("/reverse")
def reverse() -> dict[str, Any]:
    """Schéma reconstruit par réflexion de la base d'expérimentation (sans métadonnées sémantiques)."""
    return _out(workspace().db.reverse_schema("reverse"))
