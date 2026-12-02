from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .api import data, decision, generation, grammar, nlp, schema, store, transition

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="Neuro-Symbolic Grammar Playground", version="0.3.0",
              description="Grammaires, réseau de transition, NLP local, fournisseurs d'entrée dynamiques "
                          "et modèles de décision interchangeables")
for r in (grammar, schema, data, nlp, generation, transition, store, decision):
    app.include_router(r.router)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")

templates = Jinja2Templates(directory=BASE_DIR / "templates")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request, "index.html", {"version": app.version})
