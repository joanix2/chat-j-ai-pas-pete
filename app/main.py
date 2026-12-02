"""Application FastAPI : API JSON (`/api/*`) et cinq onglets — Syntaxe, Sémantique, Décision, Chat, Benchmark."""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .api import benchmark, chat, data, decision, generation, grammar, nlp, schema, semantics, store, transition
from .config import settings
from .core.decision.learned import REGISTRY

BASE_DIR = Path(__file__).resolve().parent

TABS = [("syntax", "Syntaxe"), ("semantics", "Sémantique"), ("decision", "Décision"), ("chat", "Chat"), ("benchmark", "Benchmark")]


@asynccontextmanager
async def lifespan(_: FastAPI):
    REGISTRY.set_directory(settings.models_dir)
    REGISTRY.load_directory()
    yield


app = FastAPI(title="Neuro-Symbolic Playground", version="0.4.0", lifespan=lifespan,
              description="Question en langage naturel -> programme symbolique (AST) -> SQL -> SQLite, "
                          "avec NLP local, recherche sémantique, grammaire contextuelle et modèles de décision "
                          "interchangeables")
for r in (grammar, schema, data, nlp, semantics, generation, transition, store, decision, chat, benchmark):
    app.include_router(r.router)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")

templates = Jinja2Templates(directory=BASE_DIR / "templates")


def _page(request: Request, tab: str) -> HTMLResponse:
    return templates.TemplateResponse(request, f"{tab}.html", {"version": app.version, "tabs": TABS, "tab": tab,
                                                               "question": request.query_params.get("q", "")})


@app.get("/", include_in_schema=False)
def index() -> RedirectResponse:
    return RedirectResponse("/chat")


@app.get("/syntax", response_class=HTMLResponse, include_in_schema=False)
def syntax_page(request: Request) -> HTMLResponse:
    return _page(request, "syntax")


@app.get("/semantics", response_class=HTMLResponse, include_in_schema=False)
def semantics_page(request: Request) -> HTMLResponse:
    return _page(request, "semantics")


@app.get("/decision", response_class=HTMLResponse, include_in_schema=False)
def decision_page(request: Request) -> HTMLResponse:
    return _page(request, "decision")


@app.get("/chat", response_class=HTMLResponse, include_in_schema=False)
def chat_page(request: Request) -> HTMLResponse:
    return _page(request, "chat")


@app.get("/benchmark", response_class=HTMLResponse, include_in_schema=False)
def benchmark_page(request: Request) -> HTMLResponse:
    return _page(request, "benchmark")
