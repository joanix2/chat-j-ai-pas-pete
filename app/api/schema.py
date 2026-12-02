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
def get_schema(name: str | None = None) -> dict[str, Any]:
    try:
        return {**_out(workspace().get_schema(name)), "active": workspace().active}
    except KeyError as e:
        raise http_error(404, str(e)) from None


@router.get("/list")
def list_schemas() -> dict[str, Any]:
    ws = workspace()
    out = []
    for n in ws.schema_names():
        s = ws.get_schema(n)
        out.append({"name": n, "entities": len(s.entities), "relationships": len(s.relationships),
                    "description": s.description, "database": ws.db_path_for(n).exists()})
    return {"active": ws.active, "schemas": out}


@router.post("/activate/{name}")
def activate(name: str) -> dict[str, Any]:
    try:
        workspace().activate(name)
    except KeyError as e:
        raise http_error(404, str(e)) from None
    return {"active": name}


@router.delete("/{name}")
def delete_schema(name: str) -> dict[str, Any]:
    ws = workspace()
    if not ws.has_schema(name):
        raise http_error(404, f"schéma inconnu : {name}")
    try:
        ws.delete_schema(name)
    except ValueError as e:
        raise http_error(409, str(e)) from None
    return {"deleted": name, "active": ws.active}


@router.post("/validate")
def validate(raw: dict[str, Any]) -> dict[str, Any]:
    return _out(_parse(raw))


@router.put("")
def save(raw: dict[str, Any], previous_name: str | None = None, create: bool = False) -> dict[str, Any]:
    """Enregistre le schéma actif (renommage possible) ou, avec `create=true`, un nouveau schéma activé."""
    schema = _parse(raw)
    out = _out(schema)
    if schema.has_errors():
        raise http_error(422, "Le schéma contient des erreurs", diagnostics=out["diagnostics"])
    ws = workspace()
    if create:
        if ws.has_schema(schema.name):
            raise http_error(409, f"un schéma nommé {schema.name} existe déjà")
        ws.save_schema(schema)
        ws.activate(schema.name)
    else:
        ws.save_schema(schema, previous_name=previous_name or ws.active)
        ws.activate(schema.name)
    return {**out, "active": ws.active}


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
            ws.close_db()  # la base est rouverte après migration
            plan, executed = apply_migration(ws.db_path, target)
    except DatabaseError as e:
        raise http_error(422, str(e)) from None
    return {"plan": plan.to_dict(), "executed": executed}


@router.post("/reverse")
def reverse() -> dict[str, Any]:
    """Schéma reconstruit par réflexion de la base d'expérimentation (sans métadonnées sémantiques)."""
    return _out(workspace().db.reverse_schema("reverse"))
