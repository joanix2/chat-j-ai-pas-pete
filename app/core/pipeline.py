"""Pipeline neuro-symbolique commun : question -> analyse -> concepts -> contexte -> fournisseurs -> décisions ->
AST -> validation -> compilation -> exécution SQLite en lecture seule -> réponse structurée.

Tous les onglets inspectent ce même pipeline : Syntaxe (étape 1-2), Sémantique (3), Décision (4-8), Chat (tout).
Il n'y a pas d'autre chemin « question -> réponse » dans l'application.

Fiabilité (jamais présumée) :
- `answered`   : dérivation complète, AST validé, requête exécutée, et toute information « porteuse de sens » de la
                 question (valeurs, périodes, comparateurs, rôles, agrégats) est utilisée par le programme ;
- `partial`    : un programme valide a été exécuté mais une partie de la question n'est pas utilisée ;
- `unreliable` : le modèle de décision n'est pas conditionné par la question (aléatoire, pondéré, manuel) ;
- `failed`     : aucun programme valide ; la réponse expose ce qui a été compris, les ambiguïtés et les décisions
                 ayant échoué, sans inventer de résultat.

Sélection entre dérivations : le modèle produit une dérivation gloutonne puis, s'il est conditionné, quelques
dérivations tirées selon sa propre distribution ; on retient la dérivation valide qui couvre le mieux la question
(à couverture égale, la gloutonne). C'est un re-classement symbolique explicite, pas une génération libre.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterable

from ..compilers.arithmetic import evaluate as eval_arithmetic
from ..compilers.arithmetic import is_arithmetic
from ..compilers.sql import SQLCompiler
from ..db.query import run_readonly
from ..relational import plan as P
from ..relational.explain import describe_arithmetic, describe_relational
from ..schema.model import Schema
from .compiler import CompiledGrammar, compile_grammar
from .decision.factory import MODEL_INFO, build_factory
from .generator import GenerationError, run_derivation
from .nlp.models import NLPConfig
from .nlp.pipeline import NLPPipeline
from .nodes import normalize_ast
from .providers.base import ProviderError
from .providers.registry import Context
from .transition import LimitsError, TransitionEngine, TransitionError

# Types de candidats dont l'oubli change le sens de la question (=> réponse partielle)
HARD_TYPES = frozenset({"INTEGER", "DECIMAL", "MONEY", "PERCENT", "QUANTITY", "DURATION", "DATE", "DATE_RANGE", "TIME",
                        "ENTITY", "OPERATOR", "RELATIONSHIP", "BOOLEAN", "AGGREGATION", "TEXT"})
STEPS = ("syntax", "semantics", "context", "providers", "decisions", "validation", "compilation", "execution",
         "response")
STEP_LABELS = {"syntax": "Analyse syntaxique et normalisation", "semantics": "Identification des concepts métier",
               "context": "Contexte symbolique", "providers": "Résolution des fournisseurs de symboles",
               "decisions": "Transitions autorisées et décisions", "validation": "Validation de l'AST",
               "compilation": "Compilation SQL", "execution": "Exécution SQLite (lecture seule)",
               "response": "Réponse structurée"}


@dataclass
class Environment:
    """Ce que le pipeline peut lire : schéma métier, base (fournisseur `@database.*`), chemin SQLite, valeurs."""

    schema: Schema
    database: Any | None = None
    db_path: Path | None = None
    values: dict[str, list[Any]] | None = None  # valeurs textuelles connues (liaison « Paris -> lieux.nom »)


@dataclass
class PipelineOptions:
    model: str = "heuristic"
    neural_id: str | None = None
    greedy: bool = True
    samples: int = 6  # dérivations supplémentaires tirées par un modèle conditionné (re-classement par couverture)
    seed: int = 0
    grammars: list[tuple[str, str]] = field(default_factory=list)  # (nom, texte BNF), essayées dans l'ordre
    nlp_config: NLPConfig | None = None
    execute: bool = True
    max_rows: int = 500
    max_depth: int = 12
    max_nodes: int = 200
    max_backtracks: int = 300
    weights: dict[str, float] = field(default_factory=dict)
    choices: list[str] = field(default_factory=list)  # modèle manuel
    semantic_search: Callable[[str, Any], list[dict[str, Any]]] | None = None


@lru_cache(maxsize=32)
def _compiled(text: str) -> CompiledGrammar:
    return compile_grammar(text)


class _Clock:
    def __init__(self) -> None:
        self.timings: dict[str, float] = {}
        self.status: dict[str, str] = {}

    def run(self, name: str, fn: Callable[[], Any]) -> Any:
        t = time.perf_counter()
        try:
            out = fn()
            self.status[name] = "ok"
            return out
        except Exception:
            self.status[name] = "error"
            raise
        finally:
            self.timings[name] = round((time.perf_counter() - t) * 1000, 2)

    def skip(self, name: str, why: str = "skipped") -> None:
        self.status[name] = why
        self.timings.setdefault(name, 0.0)


# -- couverture -------------------------------------------------------------------------------------------------
def _ast_tokens(ast: dict[str, Any] | None) -> Iterable[dict[str, Any]]:
    stack = [ast] if ast else []
    while stack:
        n = stack.pop()
        if n.get("candidate"):
            yield n["candidate"]
        stack.extend(n.get("children") or [])


# verbes de requête (souvent étiquetés NOUN/PROPN en tête de phrase par spaCy) : ils ne portent aucune condition
REQUEST_WORDS = frozenset("""
affiche afficher affichez montre montrer montrez liste lister listez donne donner donnez trouve trouver trouvez
cherche chercher cherchez recherche rechercher indique indiquer indiquez calcule calculer calculez compte compter
comptez sélectionne sélectionner sélectionnez extrais extraire extrayez récupère récupérer récupérez voir veux
voudrais aimerais besoin show list give find display
""".split())
# mots dont le sens est porté par la structure du programme (Distinct, jointure, attribut de lieu...) et non par
# une condition : ils n'empêchent pas le statut `answered`
STRUCTURAL_WORDS = frozenset("""
doublon doublons distinct distincts distincte distinctes unique uniques différent différents différente différentes
associé associés associée associées associer lié liés liée liées lier relié reliés reliée reliées relier rattaché
rattachés rattachée rattachées rattacher habite habitent habiter domicilie domicilié domiciliés domiciliée
domiciliées domicilier réside résident résider vit vivent vivre chaîne texte mot
""".split())


def uninterpreted_terms(analysis: Any) -> list[dict[str, Any]]:
    """Mots porteurs de sens que rien n'explique : noms, adjectifs, noms propres et participes (« livrées »).

    Les verbes conjugués (« habitent », « affiche ») sont exclus : ils portent rarement une condition à eux seuls.
    Un tel mot interdit le statut `answered` : le programme ignore peut-être une condition de la question.
    """
    morph = {t.start: (t.morph or "") for t in analysis.tokens}
    out = []
    for u in analysis.unrecognized:
        pos = u.get("pos")
        words = {u["text"].lower(), (u.get("lemma") or "").lower()}
        # mots de 3 lettres ou moins : surtout des mots-outils mal orthographiés (« qel »)
        if len(u["text"]) <= 3 or words & REQUEST_WORDS or words & STRUCTURAL_WORDS:
            continue
        if pos in ("NOUN", "PROPN", "ADJ") or (pos == "VERB" and "VerbForm=Part" in morph.get(u["start"], "")):
            out.append(u)
    return out


def coverage(ast: dict[str, Any] | None, context: dict[str, Any], rel: Any = None) -> dict[str, Any]:
    """Candidats retenus de la question utilisés (ou recouverts) par le programme, et ceux qui sont ignorés."""
    cands = [c for c in context.get("candidates", []) if c.get("preferred")]
    used_ids: set[str] = set()
    tables: set[str] = set()
    columns: set[str] = set()
    rels: set[str] = set()
    aggs: set[str] = set()
    for cand in _ast_tokens(ast):
        md = cand.get("metadata") or {}
        if md.get("input_id") and not md.get("implied"):
            used_ids.add(md["input_id"])
        if cand.get("kind") == "join_condition" and md.get("relationship"):
            rels.add(md["relationship"])
    if rel is not None:
        _plan_facts(rel, tables, columns, aggs)
    for c in cands:
        v = c.get("normalized_value")
        if c["type"] == "TABLE" and isinstance(v, dict) and v.get("table") in tables:
            used_ids.add(c["id"])
        elif c["type"] == "ATTRIBUTE" and isinstance(v, dict) and v.get("qualified") in columns:
            used_ids.add(c["id"])
        elif c["type"] == "RELATIONSHIP" and isinstance(v, dict) and v.get("relationship") in rels:
            used_ids.add(c["id"])
        elif c["type"] == "AGGREGATION" and isinstance(v, dict) and v.get("name") in aggs:
            used_ids.add(c["id"])
    # une interprétation concurrente (non préférée) utilisée par le programme couvre aussi son fragment :
    # « 30 ans » lu comme INTEGER 30 couvre la lecture DURATION du même fragment
    spans = [(c["start"], c["end"]) for c in context.get("candidates", []) if c["id"] in used_ids]
    used, unused = [], []
    for c in cands:
        covered = c["id"] in used_ids or any(a < c["end"] and c["start"] < b for a, b in spans)
        item = {"id": c["id"], "type": c["type"], "text": c["raw_text"], "start": c["start"], "end": c["end"],
                "value": c.get("normalized_value")}
        (used if covered else unused).append(item)
    hard = [u for u in unused if u["type"] in HARD_TYPES
            and not (u["type"] == "AGGREGATION" and (u["value"] or {}).get("name") == "COUNT")]
    return {"used": used, "unused": unused, "unused_hard": hard,
            "ratio": round(len(used) / len(cands), 3) if cands else 1.0}


def _plan_facts(r: Any, tables: set[str], columns: set[str], aggs: set[str]) -> None:
    def pred(p: Any) -> None:
        for name in ("col",):
            c = getattr(p, name, None)
            if isinstance(c, P.Col):
                columns.add(c.qualified)
        for name in ("left", "right", "operand"):
            sub = getattr(p, name, None)
            if sub is not None:
                pred(sub)

    while r is not None:
        if isinstance(r, P.Scan):
            tables.add(r.table)
            return
        if isinstance(r, P.Join):
            tables.add(r.table)
            columns.update({f"{r.on[0]}.{r.on[1]}", f"{r.on[2]}.{r.on[3]}"})
        elif isinstance(r, P.Filter):
            pred(r.pred)
        elif isinstance(r, P.Project):
            columns.update(c.qualified for c in r.cols)
        elif isinstance(r, P.Group):
            aggs.add(r.agg.fn)
            for c in (r.key, r.agg.col):
                if c is not None:
                    columns.add(c.qualified)
        elif isinstance(r, P.Sort):
            columns.add(r.col.qualified)
        r = getattr(r, "source", None) or getattr(r, "left", None)


# -- sérialisation ----------------------------------------------------------------------------------------------
def _step_view(s: Any, top: int = 12) -> dict[str, Any]:
    probs = s.probabilities
    cands = []
    for i, a in enumerate(s.available):
        cand = a.to_dict()
        cands.append({"id": a.id, "label": a.label, "kind": a.kind,
                      "description": (cand.get("candidate") or {}).get("description") or cand.get("rule"),
                      "probability": probs[i] if probs else None, "selected": a.id == s.selected.id})
    if probs:
        cands.sort(key=lambda c: -(c["probability"] or 0))
    return {"step": s.step, "rule": s.rule, "kind": s.kind, "node_depth": s.node_depth,
            "selected": {"id": s.selected.id, "label": s.selected.label,
                         "probability": probs[s.selected_index] if probs else None},
            "candidates": cands[:top], "available": len(s.available), "forbidden": len(s.forbidden),
            "forbidden_sample": [{"id": a.id, "label": a.label, "reason": r} for a, r in s.forbidden[:5]],
            "bindings": s.bindings}


def _close_calls(steps: list[Any], threshold: float = 0.15) -> list[dict[str, Any]]:
    """Choix de symboles concrets (table, attribut, jointure, valeur...) où le modèle hésitait : écart < `threshold`
    entre les deux actions les plus probables. Les choix de productions, structurels, ne sont pas signalés."""
    out = []
    for s in steps:
        if s.kind != "candidate" or not s.probabilities or len(s.available) < 2:
            continue
        order = sorted(range(len(s.available)), key=lambda i: -s.probabilities[i])
        a, b = order[0], order[1]
        margin = s.probabilities[a] - s.probabilities[b]
        if margin < threshold:
            out.append({"kind": "decision", "step": s.step, "rule": s.rule, "margin": round(margin, 4),
                        "options": [{"id": s.available[i].id, "label": s.available[i].label,
                                     "probability": s.probabilities[i]} for i in order[:3]]})
    return out


# -- pipeline ---------------------------------------------------------------------------------------------------
class QuestionPipeline:
    def __init__(self, nlp: NLPPipeline):
        self.nlp = nlp

    def analyze(self, question: str, env: Environment, config: NLPConfig | None) -> Any:
        return self.nlp.analyze(question, config, env.schema, env.values)

    def answer(self, question: str, env: Environment, opts: PipelineOptions) -> dict[str, Any]:
        t0 = time.perf_counter()
        clock = _Clock()
        warnings: list[str] = []
        info = MODEL_INFO.get(opts.model, {"label": opts.model, "conditioned": False})
        out: dict[str, Any] = {"question": question, "schema": env.schema.name,
                               "model": {"name": opts.model, "label": info["label"], "greedy": opts.greedy,
                                         "conditioned": info["conditioned"], "neural_id": opts.neural_id}}

        # 1-2. Syntaxe : analyse, normalisation, extraction
        analysis = clock.run("syntax", lambda: self.analyze(question, env, opts.nlp_config))
        ctx = analysis.context
        out["analysis_summary"] = {
            "original": analysis.original, "normalized": analysis.normalized, "working": analysis.working,
            "language": analysis.language, "reference_date": analysis.reference_date.isoformat(),
            "corrections": [c.model_dump() for c in analysis.corrections if c.applied],
            "values": ctx.get("values", []), "operators": ctx.get("operators", []),
            "aggregations": ctx.get("aggregations", []), "tables": ctx.get("tables", []),
            "attributes": ctx.get("attributes", []), "relationships": ctx.get("relationships", []),
            "unrecognized": analysis.unrecognized}
        warnings += [w for t in analysis.trace for w in t.warnings]

        # 3. Sémantique : liens au schéma (utilisés par les fournisseurs) + recherche sémantique (inspection)
        def semantics() -> dict[str, Any]:
            links = [l.model_dump() for l in analysis.schema_links]
            search = opts.semantic_search(question, analysis) if opts.semantic_search else []
            return {"links": links, "search": search}
        out["semantic_matches"] = clock.run("semantics", semantics)

        # 4. Contexte symbolique
        sources: dict[str, Any] = {"schema": env.schema, "input": ctx}
        if env.database is not None:
            sources["database"] = env.database
        clock.run("context", lambda: None)

        # 5-8. Fournisseurs, transitions, décisions, validation, compilation (par grammaire)
        attempts: list[dict[str, Any]] = []
        best: dict[str, Any] | None = None
        for gname, gtext in opts.grammars:
            res = self._derive(gname, gtext, sources, ctx, env, opts, clock)
            attempts.append(res)
            if res["ok"] and (best is None or res["rank"] < best["rank"]):
                best = res
        out["providers"] = {a["grammar"]: a.get("providers", {}) for a in attempts}
        out["attempts"] = [{k: a.get(k) for k in ("grammar", "ok", "error", "coverage_ratio", "unused_hard",
                                                   "validation", "derivations", "chosen_derivation")}
                           for a in attempts]

        if best is None:
            failed = max(attempts, key=lambda a: len(a.get("decisions") or []), default=None)
            out.update(status="failed", reliable=False, grammar=None, program=None, result=None,
                       reformulation=None, decisions=failed.get("decisions", []) if failed else [],
                       trajectory=failed.get("trajectory", []) if failed else [],
                       blocked=failed.get("blocked") if failed else None)
            for s in ("validation", "compilation", "execution"):
                clock.skip(s)
            ambiguities = self._ambiguities(analysis, [], None)
            out["ambiguities"] = ambiguities
            out["clarification"] = self._clarify(env.schema, ctx, ambiguities, failed=True)
            warnings += [f"{a['grammar']} : {a['error']}" for a in attempts if a.get("error")]
        else:
            out.update(grammar=best["grammar"], program=best["program"], reformulation=best["reformulation"],
                       decisions=best["decisions"], trajectory=best["trajectory"], coverage=best["coverage"])
            # 9. Exécution (lecture seule)
            result = None
            if best["program"]["target"] == "arithmetic":
                result = {"kind": "value", "value": best["value"], "expression": best["program"]["expression"]}
                clock.skip("execution", "not_applicable")
            elif not opts.execute:
                clock.skip("execution")
            elif env.db_path is None:
                warnings.append(f"aucune base pour le schéma « {env.schema.name} » : requête non exécutée")
                clock.skip("execution", "no_database")
            else:
                try:
                    prog = best["program"]
                    r = clock.run("execution", lambda: run_readonly(env.db_path, prog["sql"], prog["params"],
                                                                    max_rows=opts.max_rows))
                    result = {"kind": "table", **r}
                except Exception as e:  # noqa: BLE001 - l'erreur est montrée telle quelle
                    warnings.append(f"exécution impossible : {type(e).__name__}: {e}")
            out["result"] = result
            ambiguities = self._ambiguities(analysis, best["steps"], best["coverage"])
            loose = uninterpreted_terms(analysis)
            ambiguities += [{"kind": "uninterpreted", "fragment": t["text"], "pos": t["pos"]} for t in loose]
            out["ambiguities"] = ambiguities
            unused = best["coverage"]["unused_hard"]
            if result is None and best["program"]["target"] != "arithmetic":
                status = "failed" if opts.execute else "partial"
            elif not info["conditioned"]:
                status = "unreliable"
                warnings.insert(0, f"{info['label']} n'est pas conditionné par la question : ce programme est une "
                                   "génération exploratoire, pas une réponse à la question.")
            elif unused or loose:
                status = "partial"
                if unused:
                    warnings.insert(0, "Information de la question non utilisée par le programme : "
                                    + ", ".join(f"« {u['text']} » ({u['type']})" for u in unused))
                if loose:
                    warnings.insert(0, "Terme(s) de la question sans interprétation (ni donnée, ni valeur, ni "
                                       "opérateur) : " + ", ".join(f"« {t['text']} »" for t in loose)
                                    + " ; le programme peut ignorer une condition.")
            else:
                status = "answered"
            out["status"] = status
            out["reliable"] = status == "answered"
            out["clarification"] = (self._clarify(env.schema, ctx, ambiguities, failed=False)
                                    if status in ("partial", "failed") or any(a["kind"] == "decision" for a in ambiguities)
                                    else None)
        clock.run("response", lambda: None)
        out["warnings"] = list(dict.fromkeys(warnings))
        out["pipeline"] = [{"step": s, "label": STEP_LABELS[s], "status": clock.status.get(s, "skipped"),
                            "ms": clock.timings.get(s, 0.0)} for s in STEPS]
        out["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        out["symbolic_context"] = {k: ctx.get(k) for k in ("reference_date", "timezone", "tables", "attributes",
                                                           "relationships", "operators", "aggregations", "values")}
        return out

    # -- une grammaire --------------------------------------------------------------------------------------
    def _derive(self, gname: str, gtext: str, sources: dict[str, Any], ctx: dict[str, Any], env: Environment,
                opts: PipelineOptions, clock: _Clock) -> dict[str, Any]:
        res: dict[str, Any] = {"grammar": gname, "ok": False}
        try:
            grammar = _compiled(gtext).require_ok()
        except Exception as e:  # noqa: BLE001
            res["error"] = f"grammaire invalide : {e}"
            return res
        context = Context(sources, limit=200)

        def providers() -> dict[str, Any]:
            summary = {}
            for p in grammar.grammar.productions():
                for s in p.symbols:
                    if s.provider and not s.args and s.value not in summary:
                        try:
                            cands = context.resolve(s.value, [])
                            summary[s.value] = {"count": len(cands), "candidates": [c.surface or c.name
                                                                                    for c in cands[:8]]}
                        except ProviderError as e:
                            summary[s.value] = {"count": 0, "error": str(e)}
            return summary
        res["providers"] = clock.run("providers", providers)

        conditioned = MODEL_INFO.get(opts.model, {}).get("conditioned", False)
        runs = [(opts.seed, opts.greedy)]
        if conditioned and opts.samples > 0:
            runs += [(opts.seed + k, False) for k in range(1, opts.samples + 1)]
        engine = TransitionEngine(context, opts.max_depth, opts.max_nodes)
        derivations: list[dict[str, Any]] = []
        seen: set[str] = set()
        last_error: GenerationError | None = None
        t = time.perf_counter()
        for k, (seed, greedy) in enumerate(runs):
            try:
                factory = build_factory(opts.model, opts.weights, ctx, greedy, opts.neural_id, opts.choices)
                state, steps, backtracks = run_derivation(engine, grammar, factory(seed), opts.max_backtracks)
            except GenerationError as e:
                last_error = e
                continue
            except (LimitsError, TransitionError, ProviderError, ValueError) as e:
                res["error"] = f"{type(e).__name__}: {e}"
                break
            key = "|".join(a.id for a in state.history)
            if key in seen:
                continue
            seen.add(key)
            derivations.append(self._evaluate(k, greedy, grammar, state, steps, backtracks, env, ctx))
        clock.timings["decisions"] = round(clock.timings.get("decisions", 0) + (time.perf_counter() - t) * 1000, 2)
        # plusieurs grammaires sont essayées : l'étape réussit dès qu'une d'elles produit une dérivation
        clock.status["decisions"] = "ok" if derivations or clock.status.get("decisions") == "ok" else "error"
        res["derivations"] = len(derivations)
        valid = [d for d in derivations if d["valid"]]
        if not valid:
            if derivations:
                d = derivations[0]
                res.update(error=d["error"], decisions=[_step_view(s) for s in d["steps"]],
                           trajectory=d["trajectory"], validation=d.get("validation"))
            elif last_error is not None:
                res.update(error=str(last_error), decisions=[_step_view(s) for s in last_error.steps],
                           trajectory=[s.selected.id for s in last_error.steps], blocked=last_error.blocked)
            else:
                res.setdefault("error", "aucune dérivation")
            clock.status.setdefault("validation", "error")
            return res
        best = min(valid, key=lambda d: (len(d["coverage"]["unused_hard"]), len(d["coverage"]["unused"]),
                                         -d["log_prob"], d["index"]))
        clock.status["validation"] = clock.status["compilation"] = "ok"
        res.update(ok=True, chosen_derivation=best["index"], steps=best["steps"],
                   decisions=[_step_view(s) for s in best["steps"]], trajectory=best["trajectory"],
                   program=best["program"], reformulation=best["reformulation"], value=best.get("value"),
                   coverage=best["coverage"], coverage_ratio=best["coverage"]["ratio"],
                   unused_hard=[u["text"] for u in best["coverage"]["unused_hard"]], validation=[],
                   rank=(len(best["coverage"]["unused_hard"]), len(best["coverage"]["unused"]),
                         [g for g, _ in opts.grammars].index(gname)))
        return res

    def _evaluate(self, index: int, greedy: bool, grammar: CompiledGrammar, state: Any, steps: list[Any],
                  backtracks: int, env: Environment, ctx: dict[str, Any]) -> dict[str, Any]:
        ast = normalize_ast(grammar.grammar, state.tree())
        logp = sum(math.log(max(s.probabilities[s.selected_index], 1e-12)) for s in steps if s.probabilities)
        d: dict[str, Any] = {"index": index, "greedy": greedy, "steps": steps, "backtracks": backtracks,
                             "trajectory": [a.id for a in state.history], "ast": ast, "valid": False,
                             "log_prob": logp}
        try:
            if is_arithmetic(ast):
                ev = eval_arithmetic(ast)
                desc = describe_arithmetic(ast)
                d.update(valid=True, value=ev["value"], coverage=coverage(ast, ctx),
                         reformulation=desc["reformulation"],
                         program={"target": "arithmetic", "dsl": desc["dsl"], "expression": ev["expression"],
                                  "ast": ast, "grammar_expression": state.expression()})
                return d
            rel = P.ast_to_plan(ast)
            issues = P.check_structure(rel) + P.check_semantics(rel, env.schema)
            d["validation"] = [i.to_dict() for i in issues]
            if issues:
                d["error"] = "AST invalide : " + "; ".join(i.message for i in issues)
                d["coverage"] = coverage(ast, ctx, rel)
                return d
            q = SQLCompiler().compile_plan(rel, env.schema)
            desc = describe_relational(ast, env.schema)
            d.update(valid=True, coverage=coverage(ast, ctx, rel), reformulation=desc["reformulation"],
                     program={"target": "sql", "dsl": desc["dsl"], "sql": q.text, "params": q.params,
                              "sql_inlined": q.inlined, "columns": q.columns, "ast": ast,
                              "grammar_expression": state.expression()})
        except Exception as e:  # noqa: BLE001 - AST non compilable : dérivation écartée, erreur conservée
            d["error"] = f"{type(e).__name__}: {e}"
            d.setdefault("coverage", coverage(ast, ctx))
        return d

    # -- ambiguïtés et clarification ------------------------------------------------------------------------
    @staticmethod
    def _ambiguities(analysis: Any, steps: list[Any], cov: dict[str, Any] | None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        by_id = {c.id: c for c in analysis.candidates}
        for group, ids in (analysis.context.get("groups") or {}).items():
            members = [by_id[i] for i in ids if i in by_id]
            if len({(c.type, str(c.normalized_value)) for c in members}) > 1:
                out.append({"kind": "interpretation", "fragment": members[0].raw_text,
                            "options": [{"type": c.type, "value": c.normalized_value, "preferred": c.preferred}
                                        for c in members]})
        for l in analysis.schema_links:
            if l.status == "hypothesis":
                out.append({"kind": "schema_link", "fragment": l.raw_text, "target": l.target, "method": l.method,
                            "similarity": l.similarity})
        out += _close_calls(steps)
        for u in (cov or {}).get("unused_hard", []):
            out.append({"kind": "unused", "fragment": u["text"], "type": u["type"]})
        return out

    @staticmethod
    def _clarify(schema: Schema, ctx: dict[str, Any], ambiguities: list[dict[str, Any]], failed: bool) -> str:
        """Question de clarification construite à partir des ambiguïtés relevées (gabarits, pas de génération)."""
        for a in ambiguities:
            if a["kind"] == "unused":
                return (f"Je n'ai pas su utiliser « {a['fragment']} » ({a['type']}) dans le programme. "
                        "Pouvez-vous préciser à quelle donnée cette information se rapporte ?")
        for a in ambiguities:
            if a["kind"] == "uninterpreted":
                return (f"Je n'ai pas su interpréter « {a['fragment']} ». S'agit-il d'une valeur (par exemple un "
                        "statut) ou d'une donnée du schéma ? Vous pouvez la nommer explicitement.")
        for a in ambiguities:
            if a["kind"] == "decision" and len(a["options"]) >= 2:
                x, y = a["options"][0]["label"], a["options"][1]["label"]
                return f"Hésitation sur « {a['rule']} » : voulez-vous dire {x} ou {y} ?"
        if failed and not ctx.get("tables") and not ctx.get("values"):
            tables = ", ".join(e.display_name or e.name for e in schema.entities[:8])
            return (f"Je n'ai reconnu aucune donnée du schéma « {schema.name} » dans la question. "
                    f"Quelles données voulez-vous interroger ? ({tables})")
        if failed:
            return ("Je n'ai pas trouvé de programme valide qui utilise les éléments reconnus. "
                    "Pouvez-vous reformuler en nommant la donnée, la condition et la valeur ?")
        for a in ambiguities:
            if a["kind"] == "schema_link":
                return f"« {a['fragment']} » désigne-t-il bien {a['target']} ?"
        return ""
