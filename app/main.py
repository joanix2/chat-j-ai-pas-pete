from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .api import generation, grammar, transition

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="Grammar Playground", version="0.1.0",
              description="Éditeur de grammaires, réseaux de transition et génération procédurale d'AST")
app.include_router(grammar.router)
app.include_router(transition.router)
app.include_router(generation.router)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")

templates = Jinja2Templates(directory=BASE_DIR / "templates")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request, "index.html", {"version": app.version})
