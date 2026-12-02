"""Services partagés par les routeurs : espace de travail (schéma courant + base d'expérimentation),
cache de compilation des grammaires, pipeline NLP, contexte de dérivation, compilation/exécution d'un AST."""
from __future__ import annotations

import os
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from .compilers.arithmetic import evaluate as eval_arithmetic
from .compilers.arithmetic import is_arithmetic
from .compilers.base import CompileError
from .compilers.sql import SQLCompiler
from .core.compiler import CompiledGrammar, compile_grammar
from .core.nlp.models import NLPConfig
from .core.nlp.pipeline import NLPPipeline
from .core.providers.registry import Context
from .db.experimental import ExperimentalDatabase
from .db.query import run_readonly
from .db.seeder import seed_database
from .persistence import Store
from .schema.examples import ecommerce_schema
from .schema.model import Schema

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("GP_DATA_DIR", ROOT / "data"))
EXAMPLES_DIR = ROOT / "examples"


class Workspace:
    """Schéma courant + base SQLite d'expérimentation + magasin de documents."""

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        data_dir.mkdir(parents=True, exist_ok=True)
        self.store = Store(data_dir / "playground.sqlite")
        self.db_path = data_dir / "experimental.sqlite"
        self.lock = threading.RLock()
        self._schema: Schema | None = None
        self._db: ExperimentalDatabase | None = None

    @property
    def schema(self) -> Schema:
        with self.lock:
            if self._schema is None:
                doc = self.store.get("schema:current")
                self._schema = Schema.model_validate(doc["payload"]) if doc else ecommerce_schema()
            return self._schema

    def set_schema(self, schema: Schema) -> None:
        with self.lock:
            self._schema = schema
            self.store.put("schema", schema.name, schema.model_dump(mode="json"), "schema:current")

    @property
    def db(self) -> ExperimentalDatabase:
        """Base d'expérimentation ; créée et peuplée (graine 0) à la première utilisation."""
        with self.lock:
            if self._db is None:
                fresh = not self.db_path.exists()
                self._db = ExperimentalDatabase(self.db_path)
                if fresh:
                    self._db.create_from_schema(self.schema)
                    seed_database(self._db, self.schema, 20, seed=0)
            return self._db

    def reset_db(self) -> None:
        with self.lock:
            if self._db is not None:
                self._db.dispose()
                self._db = None
            self.db_path.unlink(missing_ok=True)


_workspace: Workspace | None = None


def workspace() -> Workspace:
    global _workspace
    if _workspace is None:
        _workspace = Workspace(DATA_DIR)
    return _workspace


def set_workspace(ws: Workspace | None) -> None:
    """Remplace l'espace de travail (tests)."""
    global _workspace
    _workspace = ws


# -- erreurs HTTP -------------------------------------------------------------------------------------------
def http_error(status: int, message: str, **extra: Any) -> HTTPException:
    return HTTPException(status, {"message": message, **extra})


# -- grammaires ---------------------------------------------------------------------------------------------
@lru_cache(maxsize=128)
def _compile_cached(text: str, start: str | None) -> CompiledGrammar:
    return compile_grammar(text, start)


def compiled_grammar(text: str, start: str | None = None, require_ok: bool = True) -> CompiledGrammar:
    c = _compile_cached(text, start or None)
    if require_ok and not c.ok:
        raise http_error(422, "La grammaire contient des erreurs",
                         diagnostics=[_diag(d) for d in c.diagnostics])
    return c


def _diag(d: Any) -> dict[str, Any]:
    return {k: getattr(d, k, None) for k in ("severity", "code", "message", "line", "column", "rule")}


def diagnostics(c: CompiledGrammar) -> list[dict[str, Any]]:
    return [_diag(d) for d in c.diagnostics]


# -- NLP ----------------------------------------------------------------------------------------------------
_pipeline: NLPPipeline | None = None
_nlp_lock = threading.Lock()
_nlp_config = NLPConfig()


def pipeline() -> NLPPipeline:
    global _pipeline
    with _nlp_lock:
        if _pipeline is None:
            _pipeline = NLPPipeline()
        return _pipeline


def nlp_config() -> NLPConfig:
    return _nlp_config


def set_nlp_config(config: NLPConfig) -> None:
    global _nlp_config
    _nlp_config = config


def resolve_schema(raw: dict[str, Any] | None) -> Schema:
    if raw is None:
        return workspace().schema
    try:
        return Schema.model_validate(raw)
    except Exception as e:  # ValidationError : message lisible
        raise http_error(422, f"Schéma invalide : {e}") from None


def analyze_question(text: str, config: NLPConfig | None, schema: Schema, with_values: bool = True):
    values = None
    if with_values:
        values = _db_values(schema)
    return pipeline().analyze(text, config or nlp_config(), schema, values)


def _db_values(schema: Schema) -> dict[str, list[Any]] | None:
    """Valeurs textuelles de la base (liaison « valeur -> colonne »), seulement si elle existe."""
    ws = workspace()
    try:
        db = ws.db
        out: dict[str, list[Any]] = {}
        for ent in schema.entities:
            for a in ent.attributes:
                if a.type == "TEXT":
                    vals = db.sample_values(ent.name, a.name, 30)
                    if vals:
                        out[f"{ent.name}.{a.name}"] = vals
        return out
    except Exception:
        return None


# -- contexte de dérivation -------------------------------------------------------------------------------
def derivation_context(schema: Schema, input_context: dict[str, Any] | None, limit: int = 200) -> Context:
    sources: dict[str, Any] = {"schema": schema}
    try:
        sources["database"] = workspace().db
    except Exception:
        pass
    if input_context is not None:
        sources["input"] = input_context
    return Context(sources, limit=limit)


# -- compilation / exécution d'un AST ----------------------------------------------------------------------
def compile_and_run(ast: dict[str, Any] | None, schema: Schema, execute: bool = False) -> dict[str, Any]:
    """Compile un AST (SQL ou arithmétique) ; retourne `{target, ok, ...}` sans jamais lever."""
    if not ast:
        return {"ok": False, "error": "pas d'AST"}
    try:
        if is_arithmetic(ast):
            return {"ok": True, **eval_arithmetic(ast)}
        q = SQLCompiler().compile(ast, schema)
        out: dict[str, Any] = {"ok": True, **q.to_dict()}
        if execute:
            try:
                ws = workspace()
                ws.db  # noqa: B018 - crée la base si nécessaire
                out["result"] = run_readonly(ws.db_path, q.text, q.params, max_rows=50)
            except Exception as e:
                out["execution_error"] = f"{type(e).__name__}: {e}"
        return out
    except (CompileError, Exception) as e:  # noqa: BLE001 - erreur exposée à l'utilisateur
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
