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
import re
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
from .providers.input import NEGATION
from .providers.registry import Context
from .transition import LimitsError, TransitionEngine, TransitionError

# Types de candidats dont l'oubli change le sens de la question (=> réponse partielle)
HARD_TYPES = frozenset({"INTEGER", "DECIMAL", "MONEY", "PERCENT", "QUANTITY", "DURATION", "DATE", "DATE_RANGE", "TIME",
                        "ENTITY", "OPERATOR", "RELATIONSHIP", "BOOLEAN", "AGGREGATION", "TEXT", "ATTRIBUTE",
                        "TABLE", "ORDER"})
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
    profiles: dict[str, dict[str, Any]] | None = None  # plages des colonnes numériques (app.db.profiles)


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
    engine_params: dict[str, Any] = field(default_factory=dict)  # paramètres des moteurs à scores (factory.get_scorer)
    beam: int = 0  # > 0 : beam search de cette largeur à la place des tirages (dérivations finales re-classées)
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


_GROUP_WORD = re.compile(r"\b(?:par|pour\s+chaque|chaque|per|by|for\s+each|each)\s+(?:(?:le|la|les|l'|l’|un|une|the)\s*)?",
                         re.I)
NUMERIC = ("INTEGER", "FLOAT", "DECIMAL")


def semantic_gaps(question: str, context: dict[str, Any], ast: dict[str, Any] | None, rel: Any,
                  schema: Schema) -> list[dict[str, Any]]:
    """Écarts de sens entre la question et le programme que la couverture des candidats ne voit pas.

    - `guess` : colonne agrégée, projetée ou de regroupement que la question ne nomme pas, choisie parmi plusieurs
      possibles (« le produit le plus cher » -> Max(poids) serait une supposition) ;
    - `negation` : la question contient une négation que le programme ne traduit pas ;
    - `grouping` : « par client », « pour chaque statut » sans regroupement dans le programme.
    Chacun interdit le statut `answered`."""
    if rel is None:
        return []
    cands = [c for c in context.get("candidates", []) if c.get("preferred")]
    mentioned = set(context.get("attributes", []))
    mentioned |= {(c.get("metadata") or {}).get("attribute") for c in cands if c["type"] == "ENTITY"} - {None}
    gaps: list[dict[str, Any]] = []
    project: list[Any] = []
    groups: list[Any] = []
    sorts: list[Any] = []
    tables: set[str] = set()
    node = rel
    while node is not None:
        if isinstance(node, P.Project):
            project += list(node.cols)
        elif isinstance(node, P.Sort):
            sorts.append(node)
        elif isinstance(node, P.Group):
            groups.append(node)
        elif isinstance(node, (P.Scan, P.Join)):
            tables.add(node.table)
        node = getattr(node, "source", None) or getattr(node, "left", None)

    fks = {(r.source, r.source_attribute) for r in schema.relationships}

    def alternatives(types: tuple[str, ...] | None) -> int:
        """Colonnes non techniques (ni clé primaire ni clé étrangère) des tables du programme."""
        n = 0
        for t in tables:
            e = schema.entity(t)
            for a in (e.attributes if e else []):
                if not a.primary_key and (t, a.name) not in fks and (types is None or a.type in types):
                    n += 1
        return n

    for g in groups:
        col = g.agg.col
        if col is not None and col.qualified not in mentioned:
            if g.agg.fn == "COUNT" or alternatives(NUMERIC if g.agg.fn in ("SUM", "AVG") else None) > 1:
                gaps.append({"kind": "guess", "fragment": g.agg.fn, "column": col.qualified,
                             "message": f"{g.agg.fn}({col.qualified}) : la colonne n'est pas nommée dans la question"})
        if g.key is not None and col is not None and g.key == col:
            gaps.append({"kind": "guess", "fragment": "regroupement", "column": g.key.qualified,
                         "message": f"regroupement et agrégation sur la même colonne {g.key.qualified}"})
        elif g.key is not None and g.key.qualified not in mentioned:
            gaps.append({"kind": "guess", "fragment": "regroupement", "column": g.key.qualified,
                         "message": f"regroupement par {g.key.qualified}, colonne non nommée dans la question"})
    # « le produit le plus cher » : colonne de tri ni nommée, ni désignée par le superlatif (« youngest » -> age)
    hints = {((c.get("normalized_value") or {}).get("hint") or "").lower() for c in context.get("candidates", [])
             if c["type"] == "ORDER"} - {""}
    for srt in sorts:
        col = srt.col
        if col is None:  # classement par l'agrégat du groupe : contrôlé avec le regroupement
            continue
        hinted = any(h in col.column.lower() for h in hints)
        if col.qualified not in mentioned and not hinted and alternatives(None) > 1:
            gaps.append({"kind": "guess", "fragment": "tri", "column": col.qualified,
                         "message": f"tri par {col.qualified}, colonne non nommée dans la question"})
    # colonnes à afficher : attributs nommés avant la première entité (« les noms des clients »), ou valeurs
    # connues ; un attribut qui suit l'entité (« clients ayant passé une commande ») qualifie une condition
    table_starts = [c["start"] for c in cands if c["type"] == "TABLE"]
    first = min(table_starts) if table_starts else None
    projectable = {c["normalized_value"]["qualified"] for c in cands if c["type"] == "ATTRIBUTE"
                   and (first is None or c["end"] <= first)}
    for col in project:
        if col.qualified not in projectable:
            gaps.append({"kind": "guess", "fragment": "projection", "column": col.qualified,
                         "message": f"colonne affichée {col.qualified} non nommée dans la question"})

    # colonnes de condition : nommées, désignées par la valeur (gazetteer, sémantique) ou seules de leur type
    for cmp in _conditions(ast):
        col = next((k["candidate"] for k in cmp["children"] if k.get("kind") == "attribute"), None)
        vals = [k["candidate"] for k in cmp["children"] if k.get("kind") in ("value", "entity")]
        if col is None:
            continue
        cmd = col.get("metadata") or {}
        q = cmd.get("qualified")
        if q in mentioned or not vals:
            continue
        supported = False
        for v in vals:
            vmd = v.get("metadata") or {}
            if vmd.get("attribute") == q:
                supported = True
            elif vmd.get("input_type") in ("MONEY", "QUANTITY", "PERCENT", "DURATION") \
                    and cmd.get("semantic_type") == vmd["input_type"]:
                supported = True
            elif ENTITY_SEMANTICS.get(vmd.get("label") or "") and cmd.get("semantic_type") in ENTITY_SEMANTICS[vmd["label"]]:
                supported = True
        if not supported and (cmp["type"] == "BetweenDates" or alternatives((col.get("type"),)) <= 1):
            supported = True  # seule colonne de son type (ou période : une seule date dans la plupart des tables)
        if not supported:
            gaps.append({"kind": "guess", "fragment": vals[0].get("name") or "condition", "column": q,
                         "message": f"condition sur {q}, colonne non nommée dans la question"})

    # « Lyon ou Paris » : deux égalités sur la même colonne reliées par And ne peuvent être vraies ensemble
    for node in _walk(ast):
        if node.get("type") == "And":
            eqs = [(c["children"][1].get("value"), c["children"][2].get("value")) for c in node["children"]
                   if c.get("type") == "Compare" and len(c["children"]) == 3 and c["children"][0].get("value") == "EQ"]
            if len(eqs) == 2 and eqs[0][0] == eqs[1][0] and eqs[0][1] != eqs[1][1]:
                gaps.append({"kind": "guess", "fragment": "et/ou", "column": eqs[0][0],
                             "message": f"deux valeurs exigées en même temps pour {eqs[0][0]} (« ou » attendu ?)"})
    if _DISJUNCTION.search(question) and not any(n.get("type") == "Or" for n in _walk(ast)) \
            and any(n.get("type") == "And" for n in _walk(ast)):
        gaps.append({"kind": "guess", "fragment": "ou", "column": "",
                     "message": "« ou » dans la question, conditions combinées par « et » dans le programme"})

    tokens = list(_ast_tokens(ast))
    if NEGATION.search(question) and not (
            any((t.get("metadata") or {}).get("negated") or t.get("name") in ("NEQ", "NOT_LIKE", "IS_NULL")
                for t in tokens) or _has_not(rel)):
        m = NEGATION.search(question)
        gaps.append({"kind": "negation", "fragment": m.group(0),
                     "message": f"négation « {m.group(0)} » non traduite par le programme"})

    # « chaque client » / « par statut » : la clé de regroupement doit porter sur ce qui suit le mot de regroupement
    # (« Combien de commandes a passé chaque client ? » regroupé par date de commande serait une autre question)
    keys = [g.key for g in groups if g.key is not None]
    if keys:
        fk_targets = {(r.source, r.source_attribute): r.target for r in schema.relationships}
        fk_targets.update({(r.target, r.target_attribute): r.source for r in schema.relationships})
        for m in _GROUP_WORD.finditer(question):
            after = [c for c in cands if c["type"] in ("TABLE", "ATTRIBUTE") and m.end() <= c["start"] <= m.end() + 1]
            if not after:
                continue
            c = after[0]
            nv = c.get("normalized_value") or {}
            if c["type"] == "ATTRIBUTE":
                ok = any(k.qualified == nv.get("qualified") for k in keys)
            else:
                ok = any(k.table == nv.get("table") or fk_targets.get((k.table, k.column)) == nv.get("table")
                         for k in keys)
            if not ok:
                frag = question[m.start():c["end"]]
                gaps.append({"kind": "grouping", "fragment": frag,
                             "message": f"« {frag} » demande un regroupement par autre chose que "
                                        + ", ".join(k.qualified for k in keys)})
            break

    if not any(g.key is not None for g in groups):
        # « la quantité moyenne par ligne » : « par » + la table même de la colonne agrégée = par ligne, sans regroupement
        agg_tables = {g.agg.col.table for g in groups if g.agg.col is not None}
        spans = [(c["start"], c["end"]) for c in cands if c["type"] in ("TABLE", "ATTRIBUTE")
                 and not (c["type"] == "TABLE" and c["normalized_value"]["table"] in agg_tables)]
        for m in _GROUP_WORD.finditer(question):
            if any(a <= m.end() < b for a, b in spans):
                frag = question[m.start():next(b for a, b in spans if a <= m.end() < b)]
                gaps.append({"kind": "grouping", "fragment": frag,
                             "message": f"« {frag} » demande un regroupement absent du programme"})
                break
    return gaps


# étiquette d'entité nommée (spaCy) -> types sémantiques d'attribut compatibles
ENTITY_SEMANTICS = {"PER": ("PERSON", "NAME"), "LOC": ("CITY", "COUNTRY", "LOCATION", "ADDRESS"),
                    "ORG": ("ORGANIZATION", "COMPANY")}
_DISJUNCTION = re.compile(r"\b(?:ou|or)\b", re.I)


def _walk(ast: dict[str, Any] | None) -> Iterable[dict[str, Any]]:
    stack = [ast] if ast else []
    while stack:
        n = stack.pop()
        yield n
        stack.extend(n.get("children") or [])


def _conditions(ast: dict[str, Any] | None) -> list[dict[str, Any]]:
    return [n for n in _walk(ast) if n.get("type") in ("Compare", "Between", "BetweenDates", "Contains", "StartsWith",
                                                         "EndsWith")]


def _has_between(rel: Any) -> bool:
    def pred(p: Any) -> bool:
        return isinstance(p, P.Between) or any(pred(getattr(p, k)) for k in ("left", "right", "operand")
                                                if getattr(p, k, None) is not None)

    node = rel
    while node is not None:
        if isinstance(node, P.Filter) and pred(node.pred):
            return True
        node = getattr(node, "source", None) or getattr(node, "left", None)
    return False


def _has_not(rel: Any) -> bool:
    def pred(p: Any) -> bool:
        if isinstance(p, P.Not):
            return True
        if isinstance(p, P.Compare) and p.op in ("NEQ", "<>", "!=", "IS_NULL", "NOT_LIKE"):
            return True
        return any(pred(getattr(p, k)) for k in ("left", "right", "operand") if getattr(p, k, None) is not None)

    node = rel
    while node is not None:
        if isinstance(node, P.Filter) and pred(node.pred):
            return True
        node = getattr(node, "source", None) or getattr(node, "left", None)
    return False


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
        elif c["type"] == "OPERATOR" and isinstance(v, dict) and v.get("name") == "BETWEEN" and _has_between(rel):
            used_ids.add(c["id"])  # opérateur sans nœud propre : porté par la production Between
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
        elif isinstance(r, P.Sort) and r.col is not None:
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
        a = self.nlp.analyze(question, config, env.schema, env.values)
        if env.profiles:
            a.context["column_profiles"] = env.profiles
        return a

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
            gaps = list(best.get("gaps", []))
            # « Quels clients s'appellent Martin ? » -> name = 'Martin' : valeur absente de la base, résultat vide.
            # Le vide vient probablement d'une égalité exacte sur un nom partiel, pas d'une absence réelle.
            if result is not None and result.get("kind") == "table" and not result.get("rows"):
                for cmp in _conditions((best["program"] or {}).get("ast")):
                    kids = cmp.get("children") or []
                    if cmp.get("type") != "Compare" or len(kids) != 3 or kids[0].get("value") != "EQ":
                        continue
                    t = kids[2].get("candidate") or {}
                    md = t.get("metadata") or {}
                    if md.get("input_type") == "ENTITY" and not md.get("attribute") and not md.get("negated"):
                        gaps.append({"kind": "unknown_value", "fragment": t.get("name"), "column": "",
                                     "message": f"« {t.get('name')} » n'est pas une valeur connue de la base et "
                                                "l'égalité exacte ne renvoie rien"})
                        break
            ambiguities += gaps
            # modèle calibré (lecteur Liquid) : décisions dont l'ensemble conforme garde plusieurs options -> abstention
            dm = best.get("decision_model")
            abstain = dm.abstentions(best["steps"]) if hasattr(dm, "abstentions") else []
            ambiguities += abstain
            if getattr(dm, "unbound", False):
                warnings.append(f"Question éloignée des exemples d'entraînement du modèle de décision (similarité "
                                f"{dm.similarity:.2f}) : à relire.")
            for cmp in _conditions((best["program"] or {}).get("ast")):
                kids = cmp.get("children") or []
                if cmp.get("type") != "Compare" or len(kids) != 3:
                    continue
                negative = kids[0].get("value") == "NEQ" or ((kids[2].get("candidate") or {}).get("metadata") or {}).get(
                    "negated")
                col = (kids[1].get("candidate") or {}).get("metadata") or {}
                if negative and col.get("nullable", True):
                    warnings.append(f"Les lignes où {col.get('qualified')} est inconnu (NULL) ne sont pas comptées : "
                                    "une valeur inconnue n'est ni égale ni différente.")
            out["ambiguities"] = ambiguities
            unused = best["coverage"]["unused_hard"]
            if result is None and best["program"]["target"] != "arithmetic":
                status = "failed" if opts.execute else "partial"
            elif not info["conditioned"]:
                status = "unreliable"
                warnings.insert(0, f"{info['label']} n'est pas conditionné par la question : ce programme est une "
                                   "génération exploratoire, pas une réponse à la question.")
            elif unused or loose or gaps or abstain:
                status = "partial"
                if abstain:
                    warnings.insert(0, "Le modèle de décision hésite (ensemble conforme à "
                                    f"{round(100 * (1 - dm.calibration.alpha))} %) : " + " ; ".join(
                                        f"{a['rule']} : " + " / ".join(o["label"] for o in a["options"]) for a in abstain)
                                    + ".")
                if gaps:
                    warnings.insert(0, "Le programme ne reflète peut-être pas la question : "
                                    + " ; ".join(g["message"] for g in gaps) + ".")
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
        if opts.beam > 0:
            runs = []  # le faisceau remplace glouton + tirages
            try:
                from .decision.search import beam_search
                model = build_factory(opts.model, opts.weights, ctx, True, opts.neural_id, opts.choices,
                                      opts.engine_params)(opts.seed)
                for k, (state, steps, _logp) in enumerate(beam_search(engine, grammar, model, opts.beam)):
                    key = "|".join(a.id for a in state.history)
                    if key not in seen:
                        seen.add(key)
                        derivations.append(self._evaluate(k, k == 0, grammar, state, steps, 0, env, ctx))
                        derivations[-1]["decision_model"] = model
            except (LimitsError, TransitionError, ProviderError, ValueError) as e:
                res["error"] = f"{type(e).__name__}: {e}"
        for k, (seed, greedy) in enumerate(runs):
            try:
                factory = build_factory(opts.model, opts.weights, ctx, greedy, opts.neural_id, opts.choices,
                                        opts.engine_params)
                model = factory(seed)
                state, steps, backtracks = run_derivation(engine, grammar, model, opts.max_backtracks)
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
            derivations[-1]["decision_model"] = model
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
        best = min(valid, key=lambda d: (len(d["coverage"]["unused_hard"]), len(d.get("gaps", [])),
                                         len(d["coverage"]["unused"]), -d["log_prob"], d["index"]))
        clock.status["validation"] = clock.status["compilation"] = "ok"
        res.update(ok=True, chosen_derivation=best["index"], steps=best["steps"], decision_model=best["decision_model"],
                   decisions=[_step_view(s) for s in best["steps"]], trajectory=best["trajectory"],
                   program=best["program"], reformulation=best["reformulation"], value=best.get("value"),
                   coverage=best["coverage"], coverage_ratio=best["coverage"]["ratio"], gaps=best.get("gaps", []),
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
                     gaps=semantic_gaps(ctx.get("question") or "", ctx, ast, rel, env.schema),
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
            if a["kind"] == "negation":
                return (f"La négation « {a['fragment']} » n'est pas prise en compte par le programme. Pouvez-vous "
                        "préciser sur quelle donnée elle porte (par exemple « dont le statut n'est pas … ») ?")
            if a["kind"] == "grouping":
                return (f"« {a['fragment']} » demande un regroupement que je n'ai pas su construire. Par quelle "
                        "colonne voulez-vous regrouper (par exemple « par nom de client ») ?")
            if a["kind"] == "unknown_value":
                return (f"Aucune ligne ne vaut exactement « {a['fragment']} ». Voulez-vous les lignes qui "
                        f"*contiennent* « {a['fragment']} » (par exemple « dont le nom contient {a['fragment']} ») ?")
            if a["kind"] == "abstain":
                return (f"J'hésite pour « {a['rule']} » entre " + " et ".join(f"« {o['label']} »" for o in a["options"][:3])
                        + ". Pouvez-vous préciser la question ?")
            if a["kind"] == "guess":
                return (f"La question ne nomme pas la colonne utilisée ({a['column']}). Laquelle voulez-vous "
                        "(par exemple « le prix », « le montant ») ?")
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
