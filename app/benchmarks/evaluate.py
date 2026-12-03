"""Évaluation du pipeline commun sur le corpus neuro-symbolique (question + schéma -> résultat SQL).

Protocole (README du corpus) : le pipeline ne reçoit que la question, le schéma et la base ; les champs gold ne
servent qu'à mesurer. Chaque base est copiée dans un dossier temporaire et interrogée en lecture seule.

Métriques produites — toutes calculées, aucune estimée :
- `values`          : rappel des valeurs attendues (`expected_values`) parmi les valeurs extraites (normalisation) ;
- `correction`      : part des variantes bruitées (`typo`) dont au moins une correction a été appliquée ;
- `schema_linking`  : rappel / précision des tables et attributs du programme gold reconnus par la liaison au schéma ;
- `navigation`      : exactitude de l'ensemble des jointures (chemins dans le graphe UML), sur les exemples à jointure ;
- `ast_exact`       : égalité de l'AST produit et de l'AST gold après normalisation documentée (`normalize_ast`) ;
- `result_exact`    : égalité des résultats SQL comme multiensembles (ordre ignoré, doublons conservés) ;
- `answered`        : part des questions auxquelles le pipeline répond avec le statut `answered` ;
- latence (ms) par question et par étape, mémoire résidente maximale du processus.

Non mesurable avec ce corpus (signalé comme tel) : l'exactitude des décisions, faute de trajectoires gold (elles
dépendent de l'ordre des actions de ce moteur). La similarité sémantique est mesurée sur les sondes
`semantic_links.jsonl` (top-1, MRR) par la recherche sémantique ; les cibles qui ne sont pas des concepts du schéma
(opérateurs : `COUNT`, `...:GTE`) sont exclues et comptées.
"""
from __future__ import annotations

import collections
import math
import resource
import shutil
import statistics
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Callable

from ..config import settings
from ..core.nlp.models import NLPConfig
from ..core.nlp.pipeline import NLPPipeline
from ..core.pipeline import Environment, PipelineOptions, QuestionPipeline
from ..db.experimental import ExperimentalDatabase
from ..relational import plan as P
from ..schema.model import Schema
from .corpus import SPLITS, Corpus

CMP_OPS = {"EQ": "Equal", "NEQ": "NotEqual", "GT": "GreaterThan", "GTE": "GreaterEqual", "LT": "LessThan",
           "LTE": "LessEqual", "LIKE": "Like"}
AGG_OPS = {"COUNT": "Count", "SUM": "Sum", "AVG": "Avg", "MIN": "Min", "MAX": "Max"}

NOT_MEASURABLE = {
    "decision_accuracy": "pas de trajectoires gold dans le corpus (elles dépendent de l'ordre des actions du moteur)",
}


@dataclass
class EvalConfig:
    splits: list[str] = field(default_factory=lambda: list(SPLITS))
    schemas: list[str] = field(default_factory=list)  # vide = tous
    variants: list[str] = field(default_factory=list)  # vide = toutes (direct, paraphrase, alternative, typo)
    limit: int = 0  # 0 = tous les exemples
    models: list[str] = field(default_factory=lambda: ["heuristic"])  # heuristic | random | weighted | neural:<id>
    samples: int = 6
    encoder: str = "none"  # encodeur des sondes sémantiques
    grammars: list[str] = field(default_factory=lambda: ["relational_input", "arithmetic_input"])

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "EvalConfig":
        d = d or {}
        cfg = cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
        bad = [s for s in cfg.splits if s not in SPLITS]
        if bad or not cfg.splits:
            raise ValueError(f"splits inconnus : {bad or 'aucun'}")
        if not cfg.models:
            raise ValueError("au moins un modèle de décision")
        if cfg.limit < 0:
            raise ValueError("limit >= 0")
        return cfg


# -- AST : plan -> format du corpus, normalisation --------------------------------------------------------------
def _attr(c: P.Col) -> dict[str, Any]:
    return {"op": "Attribute", "args": [c.table, c.column]}


def _lit(v: Any) -> dict[str, Any]:
    return {"op": "Literal", "args": [v]}


def _pred(p: Any) -> dict[str, Any]:
    if isinstance(p, P.Compare):
        if p.value is None:
            return {"op": "IsNull" if p.op == "IS_NULL" else "IsNotNull", "args": [_attr(p.col)]}
        if p.op in ("CONTAINS", "STARTS_WITH", "ENDS_WITH"):
            pattern = {"CONTAINS": "%{}%", "STARTS_WITH": "{}%", "ENDS_WITH": "%{}"}[p.op].format(p.value.value)
            return {"op": "Like", "args": [_attr(p.col), _lit(pattern)]}
        return {"op": CMP_OPS.get(p.op, p.op), "args": [_attr(p.col), _lit(p.value.value)]}
    if isinstance(p, P.BetweenDates):
        return {"op": "And", "args": [{"op": "GreaterEqual", "args": [_attr(p.col), _lit(p.start.value)]},
                                      {"op": "LessThan", "args": [_attr(p.col), _lit(p.end.value)]}]}
    if isinstance(p, P.Between):
        return {"op": "And", "args": [{"op": "GreaterEqual", "args": [_attr(p.col), _lit(p.low.value)]},
                                      {"op": "LessEqual", "args": [_attr(p.col), _lit(p.high.value)]}]}
    if isinstance(p, (P.And, P.Or)):
        return {"op": type(p).__name__, "args": [_pred(p.left), _pred(p.right)]}
    if isinstance(p, P.Not):
        return {"op": "Not", "args": [_pred(p.operand)]}
    if isinstance(p, P.InList):
        return {"op": "In", "args": [_attr(p.col), [_lit(v.value) for v in p.values]]}
    raise TypeError(type(p).__name__)


def plan_to_corpus_ast(r: Any) -> dict[str, Any]:
    if isinstance(r, P.Scan):
        return {"op": "Scan", "args": [r.table]}
    if isinstance(r, P.Join):
        lt, lc, rt, rc = r.on
        return {"op": "Join", "args": [plan_to_corpus_ast(r.left), {"op": "Scan", "args": [r.table]},
                                       {"op": "Equal", "args": [_attr(P.Col(lt, lc, "")), _attr(P.Col(rt, rc, ""))]}]}
    if isinstance(r, P.Filter):
        return {"op": "Filter", "args": [plan_to_corpus_ast(r.source), _pred(r.pred)]}
    if isinstance(r, P.Project):
        return {"op": "Project", "args": [plan_to_corpus_ast(r.source), [_attr(c) for c in r.cols]]}
    if isinstance(r, P.Distinct):
        return {"op": "Distinct", "args": [plan_to_corpus_ast(r.source)]}
    if isinstance(r, P.Group):
        agg = {"op": AGG_OPS[r.agg.fn], "args": ["*" if r.agg.col is None else _attr(r.agg.col)]}
        if r.key is None:
            return {"op": "Aggregate", "args": [plan_to_corpus_ast(r.source), agg]}
        return {"op": "GroupBy", "args": [plan_to_corpus_ast(r.source), _attr(r.key), agg]}
    if isinstance(r, P.Sort):
        if r.col is None:
            return {"op": "Sort", "args": [plan_to_corpus_ast(r.source), "aggregate", r.direction]}
        return {"op": "Sort", "args": [plan_to_corpus_ast(r.source), _attr(r.col), r.direction]}
    if isinstance(r, P.Limit):
        return {"op": "Limit", "args": [plan_to_corpus_ast(r.source), r.n]}
    raise TypeError(type(r).__name__)


def normalize_ast(node: Any, schema: Schema) -> Any:
    """Forme canonique pour la comparaison : jointures internes réduites à {tables, conditions}, filtres imbriqués fusionnés, `And` n-aire trié, égalités de jointure
    orientées, nombres en flottants arrondis, `Count(Attribute(t, clé primaire))` = `Count(*)` (une clé primaire
    n'est jamais NULL)."""
    if isinstance(node, list):
        return [normalize_ast(x, schema) for x in node]
    if not isinstance(node, dict):
        if isinstance(node, bool) or node is None:
            return node
        if isinstance(node, (int, float)):
            return round(float(node), 6)
        return node
    op, args = node["op"], node["args"]
    if op == "Count" and args and isinstance(args[0], dict) and args[0].get("op") == "Attribute":
        t, c = args[0]["args"]
        e = schema.entity(t)
        a = e.attribute(c) if e else None
        if a is not None and a.primary_key:
            return {"op": "Count", "args": ["*"]}
    if op == "Filter":
        preds = []
        src = node
        while isinstance(src, dict) and src.get("op") == "Filter":
            preds.append(src["args"][1])
            src = src["args"][0]
        pred = preds[0] if len(preds) == 1 else {"op": "And", "args": preds}
        return {"op": "Filter", "args": [normalize_ast(src, schema), normalize_ast(pred, schema)]}
    if op == "Join":  # jointures internes : commutatives et associatives -> ensemble de tables + de conditions
        scans: list[Any] = []
        conds: list[Any] = []

        def walk(n: Any) -> None:
            if isinstance(n, dict) and n.get("op") == "Join":
                walk(n["args"][0])
                walk(n["args"][1])
                conds.append(normalize_ast(n["args"][2], schema))
            else:
                scans.append(normalize_ast(n, schema))
        walk(node)
        return {"op": "JoinSet", "args": [sorted(scans, key=repr), sorted(conds, key=repr)]}
    if op in ("And", "Or"):
        flat: list[Any] = []
        for a in args:
            n = normalize_ast(a, schema)
            flat.extend(n["args"] if isinstance(n, dict) and n.get("op") == op else [n])
        return {"op": op, "args": sorted(flat, key=repr)}
    out = {"op": op, "args": [normalize_ast(a, schema) for a in args]}
    if op == "Equal" and all(isinstance(a, dict) and a.get("op") == "Attribute" for a in out["args"]):
        out["args"] = sorted(out["args"], key=repr)
    return out


def _gold_facts(ast: Any, tables: set[str], attrs: set[str], joins: set[frozenset[str]]) -> None:
    if isinstance(ast, list):
        for x in ast:
            _gold_facts(x, tables, attrs, joins)
        return
    if not isinstance(ast, dict):
        return
    if ast["op"] == "Scan":
        tables.add(ast["args"][0])
    elif ast["op"] == "Attribute":
        attrs.add(f"{ast['args'][0]}.{ast['args'][1]}")
    elif ast["op"] == "Join":
        eq = ast["args"][2]
        joins.add(frozenset(f"{a['args'][0]}.{a['args'][1]}" for a in eq["args"]))
    for a in ast["args"]:
        _gold_facts(a, tables, attrs, joins)


def mentionable_refs(ast: Any, schema: Schema) -> set[str]:
    """Références qu'une question peut nommer : tables des Scan et attributs hors clés de jointure et hors
    `Count(clé primaire)` (jamais énoncés : « combien de commandes » ne mentionne pas `orders.id`). Une table de
    liaison traversée sans être nommée (order_items) n'est pas exclue : la manquer reste compté comme un échec."""
    tables: set[str] = set()
    attrs: set[str] = set()
    joins: set[frozenset[str]] = set()
    _gold_facts(ast, tables, attrs, joins)
    keys = {a for j in joins for a in j}

    def count_pk(n: Any) -> None:
        if isinstance(n, list):
            for x in n:
                count_pk(x)
        elif isinstance(n, dict):
            if n.get("op") == "Count" and n["args"] and isinstance(n["args"][0], dict):
                a = n["args"][0]
                if a.get("op") == "Attribute":
                    e = schema.entity(a["args"][0])
                    at = e.attribute(a["args"][1]) if e else None
                    if at is not None and at.primary_key:
                        keys.add(f"{a['args'][0]}.{a['args'][1]}")
            for x in n.get("args", []):
                count_pk(x)
    count_pk(ast)
    return tables | (attrs - keys)


# -- comparaison de valeurs et de résultats ------------------------------------------------------------------
def _canon(v: Any) -> Any:
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        return round(float(v), 6)
    return str(v)


def rows_equal(a: list[list[Any]], b: list[list[Any]]) -> bool:
    return collections.Counter(tuple(map(_canon, r)) for r in a) == collections.Counter(tuple(map(_canon, r)) for r in b)


def value_found(expected: dict[str, Any], values: list[dict[str, Any]]) -> bool:
    t = expected["type"]
    for v in values:
        got = v.get("value")
        if t == "MONEY" and v["type"] == "MONEY" and isinstance(got, dict):
            if _canon(got.get("amount")) == _canon(expected["value"]) and \
                    (got.get("currency") or "EUR") == expected.get("currency", "EUR"):
                return True
        elif t == "DATE_RANGE" and v["type"] == "DATE_RANGE" and isinstance(got, dict):
            if got.get("start") == expected.get("start") and got.get("end_exclusive") == expected.get("end_exclusive"):
                return True
        elif t in ("INTEGER", "DECIMAL") and v["type"] in ("INTEGER", "DECIMAL"):
            if _canon(got) == _canon(expected["value"]):
                return True
        elif t in ("TEXT", "LOCATION", "ENTITY", "PERSON") and v["type"] in ("TEXT", "ENTITY"):
            if str(got).strip("%").casefold() == str(expected["value"]).casefold():
                return True
    return False


def _rate(xs: list[bool]) -> dict[str, Any] | None:
    return {"rate": round(sum(xs) / len(xs), 4), "n": len(xs)} if xs else None


def _rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


# -- évaluation ----------------------------------------------------------------------------------------------------
class CorpusEvaluator:
    def __init__(self, corpus: Corpus, nlp: NLPPipeline, grammar_text: Callable[[str], str]):
        self.corpus = corpus.require()
        self.pipeline = QuestionPipeline(nlp)
        self.grammar_text = grammar_text

    def _env(self, schema_id: str, tmp: Path, cache: dict[str, Environment]) -> Environment:
        if schema_id not in cache:
            schema = self.corpus.schema(schema_id)
            path = tmp / f"{schema_id}.sqlite"
            shutil.copyfile(self.corpus.database(schema_id), path)
            db = ExperimentalDatabase(path)
            values: dict[str, list[Any]] = {}
            for e in schema.entities:
                for a in e.attributes:
                    if a.type == "TEXT" and not a.primary_key:
                        vals = db.sample_values(e.name, a.name, 50)
                        if vals:
                            values[f"{e.name}.{a.name}"] = vals
            cache[schema_id] = Environment(schema, db, path, values)
        return cache[schema_id]

    def examples(self, cfg: EvalConfig) -> list[dict[str, Any]]:
        out = []
        for split in cfg.splits:
            rows = [r for r in self.corpus.examples(split)
                    if (not cfg.schemas or r["schema_id"] in cfg.schemas)
                    and (not cfg.variants or r["variant"] in cfg.variants)]
            out += rows[:cfg.limit] if cfg.limit else rows
        return out

    def run(self, cfg: EvalConfig, progress: Callable[[float | None, str | None], None] | None = None) -> dict[str, Any]:
        progress = progress or (lambda p, m: None)
        examples = self.examples(cfg)
        if not examples:
            raise ValueError("aucun exemple ne correspond à la sélection")
        grammars = [(g, self.grammar_text(g)) for g in cfg.grammars]
        t0 = time.perf_counter()
        models = []
        with tempfile.TemporaryDirectory(prefix="gp-bench-") as tmp:
            envs: dict[str, Environment] = {}
            try:
                for mi, spec in enumerate(cfg.models):
                    name, _, neural_id = spec.partition(":")
                    records = []
                    for i, ex in enumerate(examples):
                        progress((mi + i / len(examples)) / (len(cfg.models) + 1),
                                 f"{spec} : {i + 1}/{len(examples)} {ex['id']}")
                        records.append(self._one(ex, self._env(ex["schema_id"], Path(tmp), envs), name,
                                                 neural_id or None, cfg, grammars))
                    models.append({"model": spec, "summary": self._summarize(records),
                                   "examples": records})
            finally:
                for env in envs.values():
                    env.database.dispose()
        progress(len(cfg.models) / (len(cfg.models) + 1), "sondes sémantiques")
        probes = self.semantic_probes(cfg)
        return {"config": asdict(cfg), "corpus": str(self.corpus.root), "examples": len(examples),
                "models": models, "semantic_probes": probes, "not_measurable": NOT_MEASURABLE,
                "memory": {"max_rss_mb": _rss_mb()}, "elapsed_s": round(time.perf_counter() - t0, 2),
                "caveats": [
                    "Corpus synthétique et templatisé : les scores ne mesurent pas une compréhension générale.",
                    "Le modèle heuristique n'est pas entraîné : `train`/`validation`/`test` ne diffèrent que par les "
                    "domaines (généralisation à des schémas inédits par leur nom, pas par leur topologie).",
                    "L'égalité d'AST suit une normalisation documentée (normalize_ast) ; l'égalité de résultat sur une "
                    "seule base ne prouve pas l'équivalence sémantique.",
                ]}

    def _one(self, ex: dict[str, Any], env: Environment, model: str, neural_id: str | None, cfg: EvalConfig,
             grammars: list[tuple[str, str]]) -> dict[str, Any]:
        nlp = NLPConfig(reference_date=date.fromisoformat(ex["reference_date"]), timezone=ex.get("timezone",
                                                                                                "Europe/Paris"))
        opts = PipelineOptions(model=model, neural_id=neural_id, samples=cfg.samples, grammars=grammars,
                               nlp_config=nlp, max_rows=10_000, max_depth=settings.max_depth,
                               max_nodes=settings.max_nodes, max_backtracks=settings.max_backtracks)
        rec: dict[str, Any] = {"id": ex["id"], "split": ex["split"], "schema": ex["schema_id"],
                               "intent": ex["group_id"].split(".", 1)[1], "variant": ex["variant"],
                               "question": ex["question"]}
        try:
            r = self.pipeline.answer(ex["question"], env, opts)
        except Exception as e:  # noqa: BLE001 - un exemple en erreur est compté comme échec, avec la raison
            rec.update(status="error", error=f"{type(e).__name__}: {e}")
            return rec
        rec.update(status=r["status"], ms=r["total_ms"], steps={s["step"]: s["ms"] for s in r["pipeline"]},
                   dsl=(r.get("program") or {}).get("dsl"), sql=(r.get("program") or {}).get("sql_inlined"),
                   gold_dsl=ex["dsl"])
        summary = r["analysis_summary"]
        rec["values"] = [value_found(v, summary["values"]) for v in ex.get("expected_values", [])]
        rec["corrected"] = bool(summary["corrections"])
        gt, ga, gj = set(), set(), set()
        _gold_facts(ex["ast"], gt, ga, gj)
        linked = set(summary["tables"]) | set(summary["attributes"])
        # un rôle (« le demandeur ») nomme les deux tables de sa relation ; une valeur connue (« Paris ») son attribut
        for rel in summary.get("relationships", []):
            for side in str(rel).split("->"):
                linked.add(side.split(".")[0])
        for v in summary.get("values", []):
            target = str(v.get("id", "")).partition("@")[2]
            if "." in target:
                linked |= {target, target.split(".")[0]}
        gold_refs = mentionable_refs(ex["ast"], env.schema)
        rec["link_recall"] = len(gold_refs & linked) / len(gold_refs) if gold_refs else None
        rec["link_precision"] = len(gold_refs & linked) / len(linked) if linked else None
        prog = r.get("program") or {}
        if prog.get("target") == "sql":
            rel = P.ast_to_plan(prog["ast"])
            mine = plan_to_corpus_ast(rel)
            pt, pa, pj = set(), set(), set()
            _gold_facts(mine, pt, pa, pj)
            rec["ast_exact"] = normalize_ast(mine, env.schema) == normalize_ast(ex["ast"], env.schema)
            rec["joins_exact"] = (pj == gj) if gj else None
        else:
            rec["ast_exact"] = False
            rec["joins_exact"] = False if gj else None
        res = r.get("result") or {}
        rec["result_exact"] = res.get("kind") == "table" and rows_equal(res.get("rows", []), ex["expected_rows"])
        return rec

    @staticmethod
    def _summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
        def block(rs: list[dict[str, Any]]) -> dict[str, Any]:
            ms = [r["ms"] for r in rs if "ms" in r]
            vals = [v for r in rs for v in r.get("values", [])]
            recall = [r["link_recall"] for r in rs if r.get("link_recall") is not None]
            prec = [r["link_precision"] for r in rs if r.get("link_precision") is not None]
            status = collections.Counter(r["status"] for r in rs)
            return {
                "n": len(rs),
                "result_exact": _rate([bool(r.get("result_exact")) for r in rs]),
                "ast_exact": _rate([bool(r.get("ast_exact")) for r in rs]),
                "answered": _rate([r["status"] == "answered" for r in rs]),
                "values": _rate(vals),
                "correction": _rate([r.get("corrected", False) for r in rs if r["variant"] == "typo"]),
                "schema_linking": {"recall": round(statistics.mean(recall), 4) if recall else None,
                                   "precision": round(statistics.mean(prec), 4) if prec else None},
                "navigation": _rate([r["joins_exact"] for r in rs if r.get("joins_exact") is not None]),
                "status": dict(status),
                "latency_ms": {"mean": round(statistics.mean(ms), 1), "p50": round(statistics.median(ms), 1),
                               "p95": round(sorted(ms)[max(0, math.ceil(0.95 * len(ms)) - 1)], 1)} if ms else None,
            }

        out = {"overall": block(records)}
        for key in ("split", "variant", "intent", "schema"):
            groups: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
            for r in records:
                groups[r[key]].append(r)
            out[f"by_{key}"] = {k: block(v) for k, v in sorted(groups.items())}
        return out

    def semantic_probes(self, cfg: EvalConfig) -> dict[str, Any]:
        from ..core.semantics.encoders import EncoderUnavailable, get_text_encoder
        from ..core.semantics.search import SemanticSearch

        try:
            enc = get_text_encoder(cfg.encoder)
        except (EncoderUnavailable, ValueError) as e:
            return {"error": str(e)}
        searches: dict[str, SemanticSearch] = {}
        by_split: dict[str, list[int]] = collections.defaultdict(list)
        ignored = 0
        for p in self.corpus.semantic_probes():
            if (cfg.schemas and p["schema_id"] not in cfg.schemas) or p["split"] not in cfg.splits:
                continue
            s = searches.setdefault(p["schema_id"], SemanticSearch(self.corpus.schema(p["schema_id"]), enc))
            targets = list(dict.fromkeys([p["positive"], *p["hard_negatives"]]))
            res = s.rank(p["phrase"], targets)
            if p["positive"] in res["ignored"]:
                ignored += 1
                continue
            by_split[p["split"]].append(res["ranking"].index(p["positive"]) + 1)
        stats = {k: {"n": len(v), "top1": round(sum(r == 1 for r in v) / len(v), 4),
                     "mrr": round(sum(1 / r for r in v) / len(v), 4)} for k, v in sorted(by_split.items())}
        return {"encoder": cfg.encoder, "by_split": stats, "ignored_non_schema_targets": ignored}
