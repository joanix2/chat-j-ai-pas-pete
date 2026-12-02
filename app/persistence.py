"""Persistance locale (SQLite, documents JSON) : grammaires, schémas, analyses NLP, trajectoires.

Une seule table `documents(id, kind, name, payload, created_at, updated_at)`. Les charges utiles sont
des documents JSON opaques ; la validation est faite par les routeurs.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

KINDS = ("grammar", "schema", "analysis", "run", "setting", "conversation")


class StoreError(ValueError):
    pass


class Store:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._conn() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS documents(
                id TEXT PRIMARY KEY, kind TEXT NOT NULL, name TEXT NOT NULL, payload TEXT NOT NULL,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL)""")
            c.execute("CREATE INDEX IF NOT EXISTS ix_documents_kind ON documents(kind, updated_at)")

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    @staticmethod
    def _row(r: sqlite3.Row, payload: bool) -> dict[str, Any]:
        out = {"id": r["id"], "kind": r["kind"], "name": r["name"], "created_at": r["created_at"],
               "updated_at": r["updated_at"]}
        if payload:
            out["payload"] = json.loads(r["payload"])
        return out

    def put(self, kind: str, name: str, payload: Any, doc_id: str | None = None) -> dict[str, Any]:
        if kind not in KINDS:
            raise StoreError(f"type de document inconnu : {kind}")
        text = json.dumps(payload, ensure_ascii=False, default=str)
        now = self._now()
        # la relecture se fait après la sortie du bloc `with`, c'est-à-dire après le COMMIT : une relecture dans le
        # bloc passerait par une autre connexion et verrait l'ancienne version du document
        with self._lock, self._conn() as c:
            updated = False
            if doc_id is not None:
                cur = c.execute("UPDATE documents SET name=?, payload=?, updated_at=? WHERE id=? AND kind=?",
                                (name, text, now, doc_id, kind))
                updated = cur.rowcount > 0
            if not updated:
                doc_id = doc_id or uuid.uuid4().hex[:12]
                c.execute("INSERT INTO documents VALUES (?,?,?,?,?,?)", (doc_id, kind, name, text, now, now))
        return self.get(doc_id)  # type: ignore[return-value]

    def get(self, doc_id: str) -> dict[str, Any] | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
        return self._row(r, True) if r else None

    def list(self, kind: str, limit: int = 200) -> list[dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM documents WHERE kind=? ORDER BY updated_at DESC LIMIT ?",
                             (kind, limit)).fetchall()
        return [self._row(r, False) for r in rows]

    def delete(self, doc_id: str) -> bool:
        with self._lock, self._conn() as c:
            return c.execute("DELETE FROM documents WHERE id=?", (doc_id,)).rowcount > 0
