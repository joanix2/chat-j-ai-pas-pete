"""Services partagés par les routeurs : espace de travail (schémas + une base SQLite par schéma), cache de
compilation des grammaires, pipeline NLP, contexte de dérivation, compilation/exécution d'un AST."""
from __future__ import annotations

import re
import shutil
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from .compilers.arithmetic import evaluate as eval_arithmetic
from .compilers.arithmetic import is_arithmetic
from .compilers.sql import SQLCompiler
from .config import settings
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

ROOT = settings.examples_dir.parent
EXAMPLES_DIR = settings.examples_dir
_SLUG = re.compile(r"[^A-Za-z0-9_-]+")


def _slug(name: str) -> str:
    return _SLUG.sub("_", name).strip("_") or "schema"


class Workspace:
    """Schémas métier enregistrés, schéma actif et une base SQLite d'expérimentation par schéma.

    Les schémas sont des documents `schema` du magasin (identifiant `schema:<nom>`) ; la base d'un schéma est
    `databases/<nom>.sqlite`. Une base créée depuis le schéma est peuplée par Faker (graine 0) ; une base importée
    (benchmark, fichier SQLite) est conservée telle quelle.
    """

    ACTIVE_KEY = "setting:active_schema"

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        data_dir.mkdir(parents=True, exist_ok=True)
        self.db_dir = data_dir / "databases"
        self.db_dir.mkdir(exist_ok=True)
        self.store = Store(data_dir / "playground.sqlite")
        self.lock = threading.RLock()
        self._schemas: dict[str, Schema] = {}
        self._dbs: dict[str, ExperimentalDatabase] = {}
        self._migrate_legacy()
        if not self.store.list("schema"):
            self.save_schema(ecommerce_schema())
        active = self.store.get(self.ACTIVE_KEY)
        self._active = active["payload"] if active and self.has_schema(active["payload"]) else \
            self.store.list("schema")[0]["name"]

    def _migrate_legacy(self) -> None:
        """Ancien format (un seul schéma `schema:current` + `experimental.sqlite`) : converti sans perte."""
        doc = self.store.get("schema:current")
        if doc is None:
            return
        schema = Schema.model_validate(doc["payload"])
        legacy_db = self.data_dir / "experimental.sqlite"
        if legacy_db.exists() and not self.db_path_for(schema.name).exists():
            shutil.move(str(legacy_db), self.db_path_for(schema.name))
        self.store.delete("schema:current")
        self.save_schema(schema)

    # -- schémas --------------------------------------------------------------------------------------------
    def schema_names(self) -> list[str]:
        return sorted(d["name"] for d in self.store.list("schema", limit=1000))

    def has_schema(self, name: str) -> bool:
        return self.store.get(f"schema:{name}") is not None

    def get_schema(self, name: str | None = None) -> Schema:
        name = name or self.active
        with self.lock:
            if name not in self._schemas:
                doc = self.store.get(f"schema:{name}")
                if doc is None:
                    raise KeyError(f"schéma inconnu : {name}")
                self._schemas[name] = Schema.model_validate(doc["payload"])
            return self._schemas[name]

    def save_schema(self, schema: Schema, previous_name: str | None = None) -> None:
        """Enregistre un schéma ; s'il est renommé (`previous_name`), sa base suit."""
        with self.lock:
            if previous_name and previous_name != schema.name and self.has_schema(previous_name):
                self.close_db(previous_name)
                old = self.db_path_for(previous_name)
                if old.exists() and not self.db_path_for(schema.name).exists():
                    shutil.move(str(old), self.db_path_for(schema.name))
                self.store.delete(f"schema:{previous_name}")
                self._schemas.pop(previous_name, None)
                if getattr(self, "_active", None) == previous_name:
                    self.activate(schema.name)
            self._schemas[schema.name] = schema
            self.store.put("schema", schema.name, schema.model_dump(mode="json"), f"schema:{schema.name}")

    def delete_schema(self, name: str) -> None:
        with self.lock:
            if len(self.schema_names()) <= 1:
                raise ValueError("impossible de supprimer le dernier schéma")
            self.close_db(name)
            self.db_path_for(name).unlink(missing_ok=True)
            self.store.delete(f"schema:{name}")
            self._schemas.pop(name, None)
            if self._active == name:
                self.activate(self.schema_names()[0])

    @property
    def active(self) -> str:
        return self._active

    def activate(self, name: str) -> None:
        if not self.has_schema(name):
            raise KeyError(f"schéma inconnu : {name}")
        self._active = name
        self.store.put("setting", "active_schema", name, self.ACTIVE_KEY)

    # Compatibilité : schéma et base actifs
    @property
    def schema(self) -> Schema:
        return self.get_schema()

    def set_schema(self, schema: Schema) -> None:
        self.save_schema(schema, previous_name=self.active)
        self.activate(schema.name)

    # -- bases ----------------------------------------------------------------------------------------------
    def db_path_for(self, name: str) -> Path:
        return self.db_dir / f"{_slug(name)}.sqlite"

    @property
    def db_path(self) -> Path:
        return self.db_path_for(self.active)

    def database(self, name: str | None = None) -> ExperimentalDatabase:
        """Base du schéma ; créée depuis le schéma et peuplée (graine 0) à la première utilisation."""
        name = name or self.active
        with self.lock:
            if name not in self._dbs:
                path = self.db_path_for(name)
                fresh = not path.exists()
                db = ExperimentalDatabase(path)
                if fresh:
                    schema = self.get_schema(name)
                    db.create_from_schema(schema)
                    seed_database(db, schema, settings.seed_rows, seed=0)
                self._dbs[name] = db
            return self._dbs[name]

    @property
    def db(self) -> ExperimentalDatabase:
        return self.database()

    def close_db(self, name: str | None = None) -> None:
        name = name or self.active
        with self.lock:
            db = self._dbs.pop(name, None)
            if db is not None:
                db.dispose()

    def reset_db(self, name: str | None = None) -> None:
        name = name or self.active
        with self.lock:
            self.close_db(name)
            self.db_path_for(name).unlink(missing_ok=True)

    def import_database(self, schema: Schema, sqlite_file: Path, activate: bool = False) -> None:
        """Enregistre un schéma avec une base SQLite existante (copiée, jamais modifiée à la source)."""
        with self.lock:
            self.close_db(schema.name)
            shutil.copyfile(sqlite_file, self.db_path_for(schema.name))
            self.save_schema(schema)
            if activate:
                self.activate(schema.name)


_workspace: Workspace | None = None
_ws_lock = threading.Lock()


def workspace() -> Workspace:
    global _workspace
    with _ws_lock:
        if _workspace is None:
            _workspace = Workspace(settings.data_dir)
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


def example_grammar(name: str) -> str:
    path = EXAMPLES_DIR / f"{name}.bnf"
    if not path.is_file() or path.parent != EXAMPLES_DIR:
        raise KeyError(f"grammaire inconnue : {name}")
    return path.read_text(encoding="utf-8")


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


def effective_nlp_config(config: NLPConfig | None) -> NLPConfig:
    """Configuration NLP d'une requête ; sans date de référence explicite, celle de la configuration globale
    (`GP_REFERENCE_DATE` ou aujourd'hui). Tous les onglets passent par ici : une même question donne la même analyse."""
    cfg = config or nlp_config()
    if cfg.reference_date is None:
        cfg = cfg.model_copy(update={"reference_date": settings.reference_date(), "timezone": cfg.timezone})
    return cfg


def resolve_schema(raw: dict[str, Any] | None, name: str | None = None) -> Schema:
    """Schéma d'une requête : JSON fourni, sinon schéma nommé, sinon schéma actif."""
    if raw is None:
        try:
            return workspace().get_schema(name)
        except KeyError as e:
            raise http_error(404, str(e)) from None
    try:
        return Schema.model_validate(raw)
    except Exception as e:  # ValidationError : message lisible
        raise http_error(422, f"Schéma invalide : {e}") from None


def database_for(schema: Schema) -> ExperimentalDatabase | None:
    """Base associée à un schéma enregistré (même nom) ; None pour un schéma non enregistré."""
    ws = workspace()
    if not ws.has_schema(schema.name):
        return None
    try:
        return ws.database(schema.name)
    except Exception:  # noqa: BLE001 - schéma invalide : pas de base
        return None


def analyze_question(text: str, config: NLPConfig | None, schema: Schema, with_values: bool = True):
    values = _db_values(schema) if with_values else None
    return pipeline().analyze(text, effective_nlp_config(config), schema, values)


def _db_values(schema: Schema) -> dict[str, list[Any]] | None:
    """Valeurs textuelles de la base (liaison « valeur -> colonne »), seulement si elle existe."""
    db = database_for(schema)
    if db is None:
        return None
    out: dict[str, list[Any]] = {}
    try:
        for ent in schema.entities:
            for a in ent.attributes:
                if a.type == "TEXT" and not a.primary_key:
                    vals = db.sample_values(ent.name, a.name, 50)
                    if vals:
                        out[f"{ent.name}.{a.name}"] = vals
    except Exception:  # noqa: BLE001 - base désynchronisée du schéma : liaison sans valeurs
        return None
    return out


# -- contexte de dérivation -------------------------------------------------------------------------------
def derivation_context(schema: Schema, input_context: dict[str, Any] | None,
                       limit: int = settings.candidate_limit) -> Context:
    sources: dict[str, Any] = {"schema": schema}
    db = database_for(schema)
    if db is not None:
        sources["database"] = db
    if input_context is not None:
        sources["input"] = input_context
    return Context(sources, limit=limit)


# -- compilation / exécution d'un AST ----------------------------------------------------------------------
def compile_and_run(ast: dict[str, Any] | None, schema: Schema, execute: bool = False,
                    max_rows: int = 50) -> dict[str, Any]:
    """Compile un AST (SQL ou arithmétique) ; retourne `{target, ok, ...}` sans jamais lever."""
    if not ast:
        return {"ok": False, "error": "pas d'AST"}
    try:
        if is_arithmetic(ast):
            return {"ok": True, **eval_arithmetic(ast)}
        q = SQLCompiler().compile(ast, schema)
        out: dict[str, Any] = {"ok": True, **q.to_dict()}
        if execute:
            db = database_for(schema)
            if db is None:
                out["execution_error"] = f"aucune base pour le schéma « {schema.name} »"
            else:
                try:
                    out["result"] = run_readonly(db.path, q.text, q.params, max_rows=max_rows)
                except Exception as e:  # noqa: BLE001 - erreur exposée à l'utilisateur
                    out["execution_error"] = f"{type(e).__name__}: {e}"
        return out
    except Exception as e:  # noqa: BLE001 - erreur exposée à l'utilisateur
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


# -- pipeline commun (chat, onglet Décision, benchmark) ------------------------------------------------------------
def environment(schema: Schema):
    from .core.pipeline import Environment

    from .db.profiles import column_profiles

    db = database_for(schema)
    return Environment(schema=schema, database=db, db_path=db.path if db is not None else None,
                       values=_db_values(schema),
                       profiles=column_profiles(db.path, schema) if db is not None else None)


def semantic_searcher(encoder: str = "none", model: str | None = None):
    """Fonction `(question, analyse) -> correspondances` pour l'étape Sémantique du pipeline."""
    from spacy.lang.fr.stop_words import STOP_WORDS

    from .core.semantics.encoders import get_text_encoder
    from .core.semantics.search import SemanticSearch

    enc = get_text_encoder(encoder, model)

    def for_schema(schema: Schema):
        search = SemanticSearch(schema, enc)

        def run(question: str, analysis: Any) -> list[dict[str, Any]]:
            return search.search(question, analysis.tokens, top_k=3, stop_words=STOP_WORDS)
        return run
    return for_schema


def answer_question(question: str, schema: Schema | None = None, model: str = "heuristic",
                    neural_id: str | None = None, greedy: bool = True, grammars: list[str] | None = None,
                    nlp: NLPConfig | None = None, execute: bool = True, encoder: str = "none",
                    choices: list[str] | None = None, seed: int = 0) -> dict[str, Any]:
    """Point d'entrée unique « question -> réponse » de l'application."""
    from .core.pipeline import PipelineOptions, QuestionPipeline

    schema = schema or workspace().schema
    names = grammars or list(settings.question_grammars)
    opts = PipelineOptions(
        model=model, neural_id=neural_id, greedy=greedy, seed=seed, grammars=[(n, example_grammar(n)) for n in names],
        nlp_config=effective_nlp_config(nlp), execute=execute, max_rows=settings.result_rows,
        max_depth=settings.max_depth, max_nodes=settings.max_nodes, max_backtracks=settings.max_backtracks,
        choices=choices or [], semantic_search=semantic_searcher(encoder)(schema))
    return QuestionPipeline(pipeline()).answer(question, environment(schema), opts)
