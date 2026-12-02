"""Baselines sans moteur symbolique : le même LLM local (GGUF, llama.cpp) génère le SQL directement.

- `llm_sql`        : génération libre, décodage glouton. Invite « code representation » (instructions CREATE TABLE
                     + question en commentaire, puis `SELECT`), usuelle en Text-to-SQL zéro-shot (Rajkumar et al.
                     2022 ; DAIL-SQL, Gao et al. 2023). Aucun exemple, aucune ligne de données.
- `llm_sql_constrained` : même invite, décodage **contraint** par une grammaire GBNF générée depuis le schéma :
                     seuls des mots-clés SQL et des noms de tables / colonnes existants peuvent être produits.
                     Inspiré de PICARD (Scholak et al. 2021), sans en être une réimplémentation : la contrainte est
                     appliquée jeton par jeton par llama.cpp (équivalent des modes *lexing* + *parsing* sans les
                     gardes de portée des alias) ; pas de beam ni de vérification de portée.

Les deux baselines renvoient le format du pipeline (`status`, `raw_sql`, `pipeline`, `tokens`) pour être évaluées
exactement comme les moteurs neuro-symboliques.
"""
from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from typing import Any

from ..config import settings
from ..core.pipeline import Environment, PipelineOptions, QuestionPipeline

_MODELS: dict[str, Any] = {}
_LOCK = threading.Lock()


def _llm(model: str, n_threads: int = 8) -> Any:
    from llama_cpp import Llama
    path = Path(model) if Path(model).is_absolute() else settings.models_dir / "gguf" / model
    if not path.is_file():
        raise ValueError(f"modèle GGUF absent : {path}")
    with _LOCK:
        if str(path) not in _MODELS:
            _MODELS[str(path)] = Llama(model_path=str(path), n_ctx=4096, n_threads=n_threads, verbose=False)
        return _MODELS[str(path)]


def _sql_type(t: str) -> str:
    return {"INTEGER": "int", "FLOAT": "real", "BOOLEAN": "bool", "DATE": "date", "DATETIME": "datetime"}.get(t, "text")


def _q(name: str) -> str:
    return name if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) else f'"{name}"'


def schema_prompt(schema: Any) -> str:
    out = []
    for e in schema.entities:
        cols = [f"  {_q(a.name)} {_sql_type(a.type)}" for a in e.attributes]
        pk = [a.name for a in e.attributes if a.primary_key]
        if pk:
            cols.append(f"  primary key ({', '.join(map(_q, pk))})")
        for r in schema.relationships:
            if r.source == e.name:
                cols.append(f"  foreign key ({_q(r.source_attribute)}) references {_q(r.target)}({_q(r.target_attribute)})")
        out.append(f"CREATE TABLE {_q(e.name)} (\n" + ",\n".join(cols) + "\n);")
    return "\n".join(out)


def prompt(schema: Any, question: str) -> str:
    return (f"{schema_prompt(schema)}\n-- Using valid SQLite, answer the following question for the tables provided "
            f"above.\n-- {question}\nSELECT")


def _gbnf_lit(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def gbnf(schema: Any) -> str:
    """Grammaire GBNF d'un sous-ensemble large de SQLite (celui de Spider : jointures, sous-requêtes, GROUP BY,
    HAVING, ORDER BY, LIMIT, UNION / INTERSECT / EXCEPT), dont les identifiants sont limités au schéma.
    La génération commence après `SELECT` (déjà dans l'invite)."""
    tables = sorted({e.name for e in schema.entities})
    cols = sorted({a.name for e in schema.entities for a in e.attributes})
    alt = lambda xs: " | ".join(_gbnf_lit(_q(x)) for x in xs)  # noqa: E731
    return rf'''
root ::= selectbody setop? ws? ";"?
setop ::= ws ("UNION" | "INTERSECT" | "EXCEPT") ws "SELECT" ws selectbody
query ::= "SELECT" ws selectbody
selectbody ::= ws? ("DISTINCT" ws)? items ws "FROM" ws from (ws "WHERE" ws cond)? (ws "GROUP BY" ws colref (ws? "," ws? colref)*)? (ws "HAVING" ws cond)? (ws "ORDER BY" ws orderitem (ws? "," ws? orderitem)*)? (ws "LIMIT" ws num)?
items ::= item (ws? "," ws? item)*
item ::= "*" | agg | colref | expr
agg ::= ("COUNT" | "count" | "SUM" | "sum" | "AVG" | "avg" | "MIN" | "min" | "MAX" | "max") "(" ("DISTINCT" ws)? (colref | "*") ")"
expr ::= (agg | colref) ws? ("+" | "-" | "*" | "/") ws? (agg | colref | num)
from ::= tableref (ws "JOIN" ws tableref (ws "ON" ws colref ws? "=" ws? colref)?)* | "(" query ")" (ws "AS" ws alias)?
tableref ::= table (ws "AS" ws alias)?
alias ::= "T1" | "T2" | "T3" | "T4" | "T5" | "T6"
table ::= {alt(tables)}
column ::= {alt(cols)}
colref ::= ((alias | table) ".")? column
orderitem ::= (agg | colref | expr) (ws ("ASC" | "DESC"))?
cond ::= pred (ws ("AND" | "OR") ws pred)*
pred ::= "NOT" ws pred | "(" ws? cond ws? ")" | operand ws? cmp ws? (value | operand | "(" ws? query ws? ")") | operand ws ("NOT" ws)? "IN" ws "(" ws? query ws? ")" | operand ws ("NOT" ws)? "LIKE" ws str | operand ws "BETWEEN" ws value ws "AND" ws value | operand ws "IS" ws ("NOT" ws)? "NULL"
operand ::= agg | colref
cmp ::= "=" | "!=" | "<>" | ">=" | "<=" | ">" | "<"
value ::= num | str
num ::= "-"? [0-9]+ ("." [0-9]+)?
str ::= "'" [^'\n]* "'" | "\"" [^"\n]* "\""
ws ::= " "
'''


class LLMDirectSQL:
    """Baseline : LLM -> SQL, sans moteur symbolique."""

    def __init__(self, constrained: bool):
        self.constrained = constrained
        self._grammars: dict[str, Any] = {}

    def describe(self) -> dict[str, Any]:
        return {"label": "LLM -> SQL contraint par grammaire (inspiré de PICARD)" if self.constrained
                else "LLM -> SQL direct (génération libre)", "family": "baseline", "decision_model": None,
                "conditioned": True, "defaults": {"model": "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"}}

    def answer(self, qp: QuestionPipeline, question: str, env: Environment, opts: PipelineOptions) -> dict[str, Any]:
        params = opts.engine_params or {}
        llm = _llm(params.get("model", "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"), int(params.get("n_threads", 8)))
        text = prompt(env.schema, question)
        kw: dict[str, Any] = {}
        if self.constrained:
            from llama_cpp import LlamaGrammar
            key = env.schema.name
            if key not in self._grammars:
                self._grammars[key] = LlamaGrammar.from_string(gbnf(env.schema), verbose=False)
            kw["grammar"] = self._grammars[key]
        t = time.perf_counter()
        with _LOCK:
            out = llm.create_completion(text, max_tokens=int(params.get("max_tokens", 160)), temperature=0.0,
                                        stop=[";", "\n\n", "--"], **kw)
        ms = round((time.perf_counter() - t) * 1000, 2)
        body = out["choices"][0]["text"]
        sql = ("SELECT " + body.strip()).split(";")[0].strip()
        usage = out.get("usage") or {}
        return {"status": "answered" if body.strip() else "failed", "raw_sql": sql or None, "program": None,
                "tokens": usage.get("total_tokens", 0), "decisions": [],
                "pipeline": [{"step": "generation", "ms": ms}], "warnings": []}
