"""Contrat commun des moteurs de décision et moteurs à scores.

Un moteur reçoit **l'état courant** (arbre partiel, historique), **la question**, **le contexte sémantique** (analyse et
liaisons au schéma) et **l'ensemble des transitions autorisées** ; il renvoie **un score par transition** (log-score,
plus grand = meilleur). Il ne peut ni ajouter ni retirer de transition : le graphe garantit la validité structurelle.

    class TransitionScorer:
        def score(self, state, question, context, actions) -> list[float]

`ScorerDecisionModel` adapte n'importe quel `TransitionScorer` à l'interface `DecisionModel` du moteur de transitions
(choix glouton ou tirage selon softmax(score / température)) ; il est donc utilisable par le pipeline commun, le beam
search et l'oracle sans autre code.

Moteurs fournis :
- `HeuristicScorer` : règles syntaxiques et symboliques existantes (HeuristicDecisionModel), exprimées en log-poids ;
- `EmbeddingScorer` : similarité cosinus question / description de chaque transition (encodeur préentraîné gelé) ;
- `LLMScorer`       : petit LLM local quantifié (llama.cpp) ; une invite décrit la décision et les options étiquetées
                      A, B, C… ; les logits du jeton suivant sont **masqués** sur ces seules étiquettes ;
- `EnergyScorer`    : inspiré de JEPA — chaque transition est évaluée par l'énergie de l'état futur simulé (déroulé
                      glouton jusqu'à un programme complet) ; énergie = éléments de la question non utilisés + distance
                      d'embedding question / reformulation du programme ;
- `HybridScorer`    : produit d'experts pondéré (somme des log-scores normalisés).
"""
from __future__ import annotations

import math
import random
import threading
from collections import OrderedDict
from typing import Any, Mapping, Sequence

from ..transition import Action, State
from .models import DecisionModel, _require

# -- descriptions lisibles des transitions ----------------------------------------------------------------------
# (règle, étiquette AST ou fragment de production) -> description en langage naturel (anglais : langue des invites)
_PRODUCTIONS: list[tuple[str, str, str]] = [   # première correspondance (règle, fragment du membre droit)
    ("Body", "Ranked(", "the groups with the most or fewest rows (group, count, sort by the count, keep the top)"),
    ("Body", "SortedL(", "the top rows by a column (sort, then keep the first rows)"),
    ("Body", "Sorted(", "all rows sorted by a column"),
    ("Body", '"SUMMARY"', "compute one aggregate value (count, sum, average, min or max) over the rows"),
    ("Body", '"GROUP"', "group rows by a column and compute an aggregate for each group"),
    ("Body", '"DISTINCT"', "list the distinct values of specific columns"),
    ("Body", "Proj(", "list specific columns of the rows"),
    ("Body", "Source(", "list whole rows (all columns)"),
    ("Source", '"FILTER"', "keep only rows satisfying a condition"),
    ("Source", "Rel(", "keep all rows (no condition)"),
    ("Rel", '"JOIN"', "join with a related table"),
    ("Rel", '"SCAN"', "read a single table"),
    ("Cols", " as c4", "four columns"),
    ("Cols", " as c3", "three columns"),
    ("Cols", "differs", "two columns"),
    ("Cols", "columns", "one column"),
    ("Pred", '"AND"', "two conditions that must both hold (AND)"),
    ("Pred", '"OR"', "two conditions, either may hold (OR)"),
    ("Pred", "Cmp(", "one condition"),
    ("Cmp", '"BETWEENDATES"', "a date column within a period"),
    ("Cmp", "range_comparator", "a date column before or after a date"),
    ("Cmp", "input.between", "a column between two values"),
    ("Cmp", "implicit_equality", "a column equal to a value"),
    ("Cmp", "comparators", "a column compared to a value with an operator"),
    ("Agg", '"*"', "count all rows"),
    ("Agg", "aggregations", "an aggregate function applied to a column"),
]


def describe(action: Action, schema: Any = None) -> str:
    """Description d'une transition, indépendante de la question et de la langue de l'analyse (même texte pour tous
    les moteurs) : productions par leur sens, tables et colonnes par leur nom et leur nom naturel du schéma."""
    if action.kind == "production":
        rule = (action.rule or "").split("(")[0]
        for r, key, text in _PRODUCTIONS:
            if r == rule and key in action.label:
                return text
        return action.label
    c = action.candidate
    if c is None:
        return action.label
    md = c.metadata or {}
    if c.kind == "table":
        ent = schema.entity(c.name) if schema is not None else None
        disp = (ent.display_name if ent is not None else "") or ""
        return f"table {c.name}" + (f" ({disp})" if disp and disp.lower() != c.name.lower() else "")
    if c.kind == "attribute":
        table, col = md.get("table") or "", md.get("column") or c.name
        ent = schema.entity(table) if schema is not None and table else None
        att = ent.attribute(col) if ent is not None else None
        disp = (att.display_name if att is not None else "") or ""
        return f"column {table + '.' if table else ''}{col}" + (
            f" ({disp})" if disp and disp.lower() != col.lower().replace("_", " ") else "") + f", type {c.type}"
    if c.kind == "value":
        return f"value {c.text or c.name}"
    return f"{c.kind} {c.name}"


def _softmax(xs: Sequence[float], temperature: float = 1.0) -> list[float]:
    if not xs:
        return []
    t = max(temperature, 1e-6)
    m = max(xs)
    if m == -math.inf:
        return [1 / len(xs)] * len(xs)
    e = [math.exp((x - m) / t) if x > -math.inf else 0.0 for x in xs]
    s = sum(e)
    return [v / s for v in e]


def _question(state: State, context: Mapping[str, Any] | None) -> str:
    ctx = context if context is not None else state.context.sources.get("input") or {}
    return str(ctx.get("question") or ctx.get("working") or "")


class TransitionScorer:
    """Classe de base : `score` doit renvoyer un log-score fini (ou -inf) par action, dans l'ordre reçu."""

    name = "abstract"
    #: nombre de jetons de modèle consommés (LLM), cumulé ; 0 pour les moteurs sans jetons
    tokens = 0

    def score(self, state: State, question: str, context: Mapping[str, Any] | None,
              actions: Sequence[Action]) -> list[float]:
        raise NotImplementedError

    def describe_engine(self) -> dict[str, Any]:
        return {"name": self.name}


class ScorerDecisionModel(DecisionModel):
    """`TransitionScorer` -> `DecisionModel`. Les scores d'un même état sont mis en cache (glouton + tirages)."""

    conditioned = True

    def __init__(self, scorer: TransitionScorer, context: Mapping[str, Any] | None, seed: int | None = None,
                 greedy: bool = True, temperature: float = 1.0):
        self.scorer, self.context = scorer, context
        self.greedy, self.temperature = greedy, temperature
        self.name = scorer.name
        self._rng = random.Random(seed)

    def _scores(self, state: State, actions: Sequence[Action]) -> list[float]:
        if len(actions) == 1:
            return [0.0]
        return self.scorer.score(state, _question(state, self.context), self.context, actions)

    def distribution(self, state: State, available_actions: Sequence[Action]) -> list[float] | None:
        acts = _require(available_actions)
        return _softmax(self._scores(state, acts), self.temperature)

    def select(self, state: State, available_actions: Sequence[Action]) -> Action:
        acts = _require(available_actions)
        p = self.distribution(state, acts) or [1 / len(acts)] * len(acts)
        if self.greedy:
            return acts[max(range(len(acts)), key=lambda i: p[i])]
        return self._rng.choices(acts, weights=p, k=1)[0]


class _LRU(OrderedDict):
    def __init__(self, size: int = 4096):
        super().__init__()
        self.size = size

    def get_or(self, key: Any, fn: Any) -> Any:
        if key in self:
            self.move_to_end(key)
            return self[key]
        v = self[key] = fn()
        if len(self) > self.size:
            self.popitem(last=False)
        return v


def _state_key(question: str, state: State, actions: Sequence[Action]) -> tuple:
    return (question, tuple(a.id for a in state.history), tuple(a.id for a in actions))


# -- règles ------------------------------------------------------------------------------------------------------
class HeuristicScorer(TransitionScorer):
    name = "heuristic"

    def score(self, state, question, context, actions):
        from .heuristic import HeuristicDecisionModel
        p = HeuristicDecisionModel(context, greedy=True).distribution(state, actions) or [1.0] * len(actions)
        return [math.log(x) if x > 0 else -math.inf for x in p]


# -- embeddings ---------------------------------------------------------------------------------------------------
class EmbeddingScorer(TransitionScorer):
    """Cosinus question / description. Les choix de structure (productions) n'ont pas d'ancrage lexical fiable : ils
    reçoivent le même score (décision laissée au poids de la grammaire), ce qui mesure honnêtement ce que des
    embeddings seuls apportent."""

    name = "embedding"

    def __init__(self, encoder: str = "sentence_transformers", scale: float = 20.0, use_grammar_weights: bool = True):
        from ..semantics.encoders import get_text_encoder
        self.encoder_name = encoder
        self.encoder = get_text_encoder(encoder)
        self.scale, self.use_grammar_weights = scale, use_grammar_weights
        self._cache: dict[str, Any] = {}
        self._lock = threading.Lock()

    def _vec(self, text: str) -> Any:
        with self._lock:
            if text not in self._cache:
                self._cache[text] = self.encoder.encode([text])[0]
            return self._cache[text]

    @staticmethod
    def _cos(a: Any, b: Any) -> float:
        num = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a)) or 1.0
        nb = math.sqrt(sum(y * y for y in b)) or 1.0
        return num / (na * nb)

    def score(self, state, question, context, actions):
        if all(a.kind == "production" for a in actions):
            if not self.use_grammar_weights:
                return [0.0] * len(actions)
            out = []
            for a in actions:
                try:
                    w = state.grammar.grammar.production(a.production_id).weight or 1.0
                except Exception:  # noqa: BLE001
                    w = 1.0
                out.append(math.log(w))
            return out
        q = self._vec(question)
        schema = state.context.sources.get("schema")
        return [self.scale * self._cos(q, self._vec(describe(a, schema))) for a in actions]

    def describe_engine(self):
        return {"name": self.name, "encoder": self.encoder_name}


# -- LLM local, logits masqués --------------------------------------------------------------------------------------
LETTERS = [chr(ord("A") + i) for i in range(26)]


class LLMScorer(TransitionScorer):
    """Petit LLM local (GGUF via llama.cpp). Invite = schéma compact + question + décisions déjà prises + options
    étiquetées ; score = logit du jeton d'étiquette, **masqué** sur les seules étiquettes des transitions autorisées.

    Au-delà de 26 options, les suivantes reçoivent le score minimal observé (jamais exclues ; signalé par
    `overflow`). Le préfixe (schéma + question) est évalué une fois par question puis réutilisé (cache KV)."""

    name = "llm"

    def __init__(self, model_path: str, n_ctx: int = 4096, n_threads: int = 8, max_columns: int = 40,
                 debias: bool = True, history: int = 16):
        from llama_cpp import Llama
        self.model_path = model_path
        self.llm = Llama(model_path=model_path, n_ctx=n_ctx, n_threads=n_threads, verbose=False)
        self.n_vocab = self.llm.n_vocab()
        self.letter_ids = [self.llm.tokenize(f" {c}".encode(), add_bos=False)[0] for c in LETTERS]
        self.max_columns = max_columns
        # débiaisage par permutation : les petits modèles favorisent une position (souvent « A ») ; chaque décision
        # est notée dans l'ordre reçu puis dans l'ordre inverse, et les deux logits d'une option sont moyennés
        self.debias = debias
        self.history = history  # nombre de décisions passées rappelées dans l'invite
        self._kv: list[int] = []   # jetons actuellement dans le cache KV
        self._prefix_reuse = True  # désactivé si le modèle ne supporte pas la troncature du cache (couches récurrentes)
        self._cache = _LRU()
        self._lock = threading.Lock()
        self.overflow = 0
        self.tokens = 0

    def _schema_text(self, state: State) -> str:
        schema = state.context.sources.get("schema")
        if schema is None:
            return ""
        lines = []
        for e in schema.entities:
            cols = ", ".join(a.name for a in e.attributes[: self.max_columns])
            lines.append(f"- {e.name}({cols})")
        for r in schema.relationships:
            lines.append(f"- {r.source}.{r.source_attribute} -> {r.target}.{r.target_attribute}")
        return "\n".join(lines)

    def _logits(self) -> Any:
        import llama_cpp
        import numpy as np
        return np.ctypeslib.as_array(llama_cpp.llama_get_logits_ith(self.llm.ctx, -1), shape=(self.n_vocab,))

    def _eval(self, text: str) -> None:
        """Évalue `text` en réutilisant le cache KV sur le plus long préfixe de jetons commun avec l'appel précédent
        (même schéma, même question, historique prolongé d'une action) : seuls les jetons nouveaux sont calculés."""
        toks = self.llm.tokenize(text.encode())
        lcp = 0
        for a, b in zip(self._kv, toks):
            if a != b:
                break
            lcp += 1
        lcp = min(lcp, len(toks) - 1)  # au moins un jeton évalué pour obtenir des logits
        if not self._prefix_reuse and lcp < len(self._kv):  # simple ajout en fin : toujours possible
            lcp = 0
            self._reset_cache()
        try:
            self.llm.n_tokens = lcp
            self.llm.eval(toks[lcp:])
        except RuntimeError:
            # modèles à couches récurrentes (LFM2…) : llama.cpp ne sait pas tronquer leur état à un préfixe ;
            # on vide le cache et on réévalue tout, puis on désactive la réutilisation pour ce modèle
            if lcp == 0:
                raise
            self._prefix_reuse = False
            self._reset_cache()
            lcp = 0
            self.llm.eval(toks)
        self.tokens += len(toks) - lcp
        self._kv = toks

    def _reset_cache(self) -> None:
        self.llm.reset()
        clear = getattr(self.llm._ctx, "kv_cache_clear", None)
        if clear is not None:
            clear()
        self._kv = []

    def score(self, state, question, context, actions):
        key = _state_key(question, state, actions)
        with self._lock:
            return self._cache.get_or(key, lambda: self._score(state, question, actions))

    def _score(self, state: State, question: str, actions: Sequence[Action]) -> list[float]:
        shown = list(actions[: len(LETTERS)])
        self.overflow += len(actions) > len(LETTERS)
        scores = self._letters(state, question, shown)
        if self.debias and len(shown) > 1:
            rev = self._letters(state, question, shown[::-1])[::-1]
            scores = [(a + b) / 2 for a, b in zip(scores, rev)]
        if len(actions) > len(shown):
            scores += [min(scores)] * (len(actions) - len(shown))
        return scores

    def _letters(self, state: State, question: str, shown: Sequence[Action]) -> list[float]:
        prefix = ("You translate a question into a database query by taking one decision at a time.\n"
                  f"Database schema:\n{self._schema_text(state)}\nQuestion: {question}\n")
        schema = state.context.sources.get("schema")
        done = [describe(a, schema) for a in state.history][-self.history:]
        rule = (state.pending and state.nodes[state.pending[0]].symbol) if state.pending else ""
        suffix = ("Decisions so far: " + ("; ".join(done) if done else "none") + "\n"
                  f"Next decision ({rule}). Options:\n"
                  + "\n".join(f"{LETTERS[i]}) {describe(a, schema)}" for i, a in enumerate(shown))
                  + "\nAnswer with the letter of the best option.\nAnswer:")
        self._eval(prefix + suffix)
        lg = self._logits()
        return [float(lg[self.letter_ids[i]]) for i in range(len(shown))]

    def describe_engine(self):
        from pathlib import Path
        return {"name": self.name, "model": Path(self.model_path).name, "overflow": self.overflow}


# -- énergie (simulation des états futurs) -----------------------------------------------------------------------
class EnergyScorer(TransitionScorer):
    """Pour chaque transition autorisée, simule l'état futur (déroulé glouton par `rollout`) jusqu'à un programme
    complet, puis mesure son énergie : E = a · (éléments de la question inutilisés) + b · (1 - cos(question,
    reformulation du programme)). Score = -E. Coûteux : n_actions déroulés par décision."""

    name = "energy"

    def __init__(self, rollout: TransitionScorer, encoder: str = "sentence_transformers", a: float = 1.0,
                 b: float = 2.0, max_rollout: int = 60):
        self.rollout, self.a, self.b, self.max_rollout = rollout, a, b, max_rollout
        self.emb = EmbeddingScorer(encoder) if b > 0 else None
        self._cache = _LRU()

    def _energy(self, state: State, context: Mapping[str, Any] | None, question: str) -> float:
        from ..nodes import normalize_ast
        from ..transition import TransitionEngine
        from ...core.pipeline import coverage
        from ...relational import plan as P
        from ...relational.explain import rel_dsl
        engine = TransitionEngine(state.context, state.budget.max_depth, state.budget.max_nodes)
        model = ScorerDecisionModel(self.rollout, context, greedy=True)
        steps = 0
        while not engine.is_terminal(state):
            acts = engine.available_actions(state)
            if not acts or steps > self.max_rollout:
                return 1e6
            state = engine.transition(state, model.select(state, acts))
            steps += 1
        ast = normalize_ast(state.grammar.grammar, state.tree())
        try:
            rel = P.ast_to_plan(ast)
        except Exception:  # noqa: BLE001
            return 1e6
        cov = coverage(ast, dict(context or {}), rel)
        e = self.a * (len(cov["unused_hard"]) + 0.5 * len(cov["unused"]))
        if self.emb is not None:
            try:
                text = rel_dsl(rel)
            except Exception:  # noqa: BLE001
                text = ""
            if text:
                e += self.b * (1 - self.emb._cos(self.emb._vec(question), self.emb._vec(text)))
        return e

    def score(self, state, question, context, actions):
        from ..transition import TransitionEngine
        engine = TransitionEngine(state.context, state.budget.max_depth, state.budget.max_nodes)
        out = []
        for a in actions:
            def compute(a: Action = a) -> float:
                try:
                    return -self._energy(engine.transition(state, a), context, question)
                except Exception:  # noqa: BLE001 - transition impossible à dérouler : énergie maximale
                    return -1e6
            out.append(self._cache.get_or((question, tuple(x.id for x in state.history), a.id), compute))
        return out


# -- hybride -------------------------------------------------------------------------------------------------------
class HybridScorer(TransitionScorer):
    """Somme pondérée des log-probabilités (softmax) de plusieurs moteurs : produit d'experts."""

    name = "hybrid"

    def __init__(self, parts: Sequence[tuple[TransitionScorer, float]]):
        self.parts = list(parts)

    def score(self, state, question, context, actions):
        total = [0.0] * len(actions)
        for scorer, w in self.parts:
            p = _softmax(scorer.score(state, question, context, actions))
            for i, x in enumerate(p):
                total[i] += w * math.log(max(x, 1e-12))
        return total

    @property
    def tokens(self) -> int:  # type: ignore[override]
        return sum(s.tokens for s, _ in self.parts)

    def describe_engine(self):
        return {"name": self.name, "parts": [{**s.describe_engine(), "weight": w} for s, w in self.parts]}
