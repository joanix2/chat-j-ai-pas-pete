"""Base d'expérimentation : tables, lignes, génération de données, console SQL en lecture seule."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Response
from pydantic import BaseModel, Field

from ..db.experimental import DatabaseError
from ..db.query import UnsafeQueryError, run_readonly
from ..db.seeder import seed_database
from ..services import http_error, workspace

router = APIRouter(prefix="/api/data", tags=["données"])


class SeedRequest(BaseModel):
    counts: dict[str, int] | int = Field(20, description="Lignes par table (ou nombre commun)")
    seed: int = Field(0, ge=0, lt=2**31)
    clear: bool = False


class QueryRequest(BaseModel):
    sql: str = Field(max_length=20_000)
    params: dict[str, Any] = Field(default_factory=dict)
    max_rows: int = Field(200, ge=1, le=1000)


class RowRequest(BaseModel):
    values: dict[str, Any] = Field(default_factory=dict)
    pk: dict[str, Any] = Field(default_factory=dict)


def _guard(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except (DatabaseError, UnsafeQueryError) as e:
        raise http_error(422, str(e)) from None


@router.get("/tables")
def tables() -> list[dict[str, Any]]:
    return workspace().db.tables()


@router.get("/tables/{table}/rows")
def rows(table: str, offset: int = 0, limit: int = 50, sort: str | None = None, desc: bool = False,
         search: str | None = None) -> dict[str, Any]:
    return _guard(workspace().db.rows, table, offset, limit, sort, desc, (), search)


@router.post("/tables/{table}/rows")
def insert_row(table: str, req: RowRequest) -> dict[str, Any]:
    return _guard(workspace().db.insert_row, table, req.values)


@router.put("/tables/{table}/rows")
def update_row(table: str, req: RowRequest) -> dict[str, Any]:
    return _guard(workspace().db.update_row, table, req.pk, req.values)


@router.delete("/tables/{table}/rows")
def delete_row(table: str, req: RowRequest) -> dict[str, bool]:
    _guard(workspace().db.delete_row, table, req.pk)
    return {"ok": True}


@router.post("/seed")
def seed(req: SeedRequest) -> dict[str, int]:
    ws = workspace()
    return _guard(seed_database, ws.db, ws.schema, req.counts, req.seed, req.clear)


@router.post("/reset")
def reset() -> list[dict[str, Any]]:
    """Recrée la base depuis le schéma courant et la peuple (graine 0)."""
    ws = workspace()
    ws.reset_db()
    return ws.db.tables()


@router.post("/query")
def query(req: QueryRequest) -> dict[str, Any]:
    ws = workspace()
    ws.db  # noqa: B018
    return _guard(run_readonly, ws.db_path, req.sql, req.params, req.max_rows)


@router.get("/export")
def export(format: str = "json", table: str | None = None) -> Response:
    db = workspace().db
    if format == "csv":
        if not table:
            raise http_error(422, "table requise pour l'export CSV")
        return Response(_guard(db.export_csv, table), media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="{table}.csv"'})
    if format == "sqlite":
        return Response(db.export_sqlite_bytes(), media_type="application/vnd.sqlite3",
                        headers={"Content-Disposition": 'attachment; filename="experimental.sqlite"'})
    import json
    return Response(json.dumps(db.export_json(), ensure_ascii=False, default=str), media_type="application/json",
                    headers={"Content-Disposition": 'attachment; filename="data.json"'})


@router.post("/import")
def import_data(payload: dict[str, Any], table: str | None = None, replace: bool = False) -> dict[str, int]:
    return _guard(workspace().db.import_json, payload, table, replace)
