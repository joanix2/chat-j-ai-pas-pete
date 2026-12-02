"""Recherche sémantique : correspondance entre les fragments d'une question et les concepts métier du schéma UML.

Cinq composantes, chacune dans [0, 1] et rapportée séparément (aucune n'est inventée : une composante absente vaut
`None` et n'entre pas dans le score combiné) :

- `lexical`      : le fragment (plié, singularisé ou lemmatisé) est le nom ou le nom d'affichage du concept ;
- `synonym`      : le fragment est un alias déclaré (ou le rôle d'une association) ;
- `orthographic` : similarité RapidFuzz (`fuzz.ratio`) avec le terme le plus proche ;
- `embedding`    : cosinus entre le fragment et la description du concept, si un encodeur est configuré ;
- `structural`   : proximité dans le graphe UML avec les concepts ancrés par d'autres fragments de la question
                   (`1 / (1 + distance)` entre tables), absente s'il n'y a pas d'ancre.

Le score combiné est la moyenne pondérée des composantes présentes : c'est une **règle de classement documentée**,
pas une probabilité calibrée.
"""
from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np
from rapidfuzz import fuzz

from ...schema.model import Schema
from ..nlp.normalization.text import fold, singular
from .encoders import TextEncoder

DEFAULT_WEIGHTS = {"lexical": 0.30, "synonym": 0.25, "orthographic": 0.15, "embedding": 0.15, "structural": 0.15}
COMPONENTS = tuple(DEFAULT_WEIGHTS)
_WORD = re.compile(r"[^\W\d_][\w'’-]*", re.UNICODE)


def _key(text: str) -> str:
    return " ".join(singular(w) for w in fold(text).replace("_", " ").split())


@dataclass
class Concept:
    id: str  # `Table`, `Table.col`, libellé d'association ou nom de concept
    kind: str  # table | attribute | relationship | concept
    label: str
    tables: tuple[str, ...]
    terms: list[tuple[str, str]] = field(default_factory=list)  # (texte, origine : name | display_name | alias | role)
    description: str = ""
    type: str | None = None

    @property
    def text(self) -> str:
        """Texte encodé pour la similarité d'embedding : libellés, alias et description."""
        parts = [t for t, _ in self.terms] + ([self.description] if self.description else [])
        return " ; ".join(dict.fromkeys(p.replace("_", " ") for p in parts if p))

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "kind": self.kind, "label": self.label, "tables": list(self.tables),
                "type": self.type, "terms": [t for t, _ in self.terms]}


def schema_concepts(schema: Schema) -> list[Concept]:
    out: list[Concept] = []
    # le rôle d'une association (« acheteur ») qualifie aussi l'attribut qui porte la clé étrangère (buyer_id)
    role_terms: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for r in schema.relationships:
        role_terms.setdefault((r.source, r.source_attribute), []).extend(
            ([(r.role, "role")] if r.role else []) + [(x, "role") for x in r.aliases])
    for e in schema.entities:
        terms = [(e.name, "name"), (e.display_name, "display_name")] + [(a, "alias") for a in e.aliases]
        out.append(Concept(e.name, "table", e.display_name or e.name, (e.name,), [t for t in terms if t[0]],
                           e.description, "RELATION"))
        for a in e.attributes:
            terms = ([(a.name, "name"), (a.display_name, "display_name")] + [(x, "alias") for x in a.aliases]
                     + role_terms.get((e.name, a.name), []))
            label = f"{e.display_name or e.name} · {a.display_name or (a.aliases[0] if a.aliases else a.name)}"
            out.append(Concept(f"{e.name}.{a.name}", "attribute", label, (e.name,), [t for t in terms if t[0]],
                               a.description, a.type))
    for r in schema.relationships:
        terms = ([(r.role, "role")] if r.role else []) + [(x, "alias") for x in r.aliases]
        if terms:
            out.append(Concept(r.label, "relationship", f"{r.source} → {r.target} ({r.role or r.label})",
                               (r.source, r.target), terms, r.description))
    for c in schema.concepts:
        terms = [(c.name, "name"), (c.display_name, "display_name")] + [(x, "alias") for x in c.aliases]
        out.append(Concept(c.name, "concept", c.display_name or c.name, tuple(c.tables), [t for t in terms if t[0]],
                           c.description or c.definition))
    return out


def table_distances(schema: Schema) -> dict[str, dict[str, int]]:
    """Distances (nombre d'associations) entre tables dans le graphe UML non orienté."""
    adj: dict[str, set[str]] = {e.name: set() for e in schema.entities}
    for r in schema.relationships:
        if r.source in adj and r.target in adj:
            adj[r.source].add(r.target)
            adj[r.target].add(r.source)
    dist: dict[str, dict[str, int]] = {}
    for start in adj:
        d = {start: 0}
        q = deque([start])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in d:
                    d[v] = d[u] + 1
                    q.append(v)
        dist[start] = d
    return dist


@dataclass
class Fragment:
    text: str
    start: int
    end: int
    lemma: str | None = None


def question_fragments(text: str, tokens: Sequence[Any] | None = None, max_n: int = 3,
                       stop_words: Iterable[str] = ()) -> list[Fragment]:
    """n-grammes contigus (1 à `max_n` mots) ; ignore ceux qui ne contiennent que des mots vides.

    `tokens` : jetons de l'analyse Syntaxe (`text`, `start`, `end`, `lemma`, `is_stop`), positions sur le texte
    original ; à défaut, découpage par expression régulière."""
    if tokens:
        words = [(t.text, t.start, t.end, t.lemma, t.is_stop) for t in tokens if _WORD.fullmatch(t.text)]
    else:
        stops = {fold(w) for w in stop_words}
        words = [(m.group(), m.start(), m.end(), None, fold(m.group()) in stops) for m in _WORD.finditer(text)]
    out: list[Fragment] = []
    for i in range(len(words)):
        for n in range(1, max_n + 1):
            win = words[i:i + n]
            if len(win) < n or all(w[4] for w in win) or win[0][4] or win[-1][4]:
                continue
            if any(win[k + 1][1] - win[k][2] > 1 for k in range(n - 1)):
                continue
            a, b = win[0][1], win[-1][2]
            lemma = " ".join((w[3] or w[0]) for w in win)
            out.append(Fragment(text[a:b], a, b, lemma))
    return out


class SemanticSearch:
    def __init__(self, schema: Schema, encoder: TextEncoder | None = None, weights: dict[str, float] | None = None):
        self.schema = schema
        self.encoder = encoder
        self.weights = {**DEFAULT_WEIGHTS, **(weights or {})}
        self.concepts = schema_concepts(schema)
        self.distances = table_distances(schema)
        self._concept_vecs: np.ndarray | None = None
        if encoder is not None and self.concepts:
            self._concept_vecs = encoder.encode([c.text for c in self.concepts])

    # -- composantes ----------------------------------------------------------------------------------------
    @staticmethod
    def _lexical(frag: Fragment, c: Concept, origins: tuple[str, ...]) -> float:
        keys = {_key(frag.text), _key(frag.lemma or frag.text)}
        return 1.0 if any(_key(t) in keys for t, o in c.terms if o in origins) else 0.0

    @staticmethod
    def _orthographic(frag: Fragment, c: Concept) -> float:
        f = fold(frag.text).replace("_", " ")
        return max((fuzz.ratio(f, fold(t).replace("_", " ")) / 100 for t, _ in c.terms), default=0.0)

    def _structural(self, c: Concept, anchors: set[str]) -> float | None:
        if not anchors:
            return None
        best = 0.0
        for t in c.tables:
            for a in anchors:
                d = self.distances.get(t, {}).get(a)
                if d is not None:
                    best = max(best, 1 / (1 + d))
        return best

    def _combine(self, comps: dict[str, float | None]) -> float:
        num = den = 0.0
        for k, v in comps.items():
            if v is not None:
                num += self.weights[k] * v
                den += self.weights[k]
        return num / den if den else 0.0

    # -- recherche ------------------------------------------------------------------------------------------
    def score_fragments(self, fragments: Sequence[Fragment], top_k: int = 5,
                        min_score: float = 0.0) -> list[dict[str, Any]]:
        emb = None
        if self.encoder is not None and fragments and self._concept_vecs is not None:
            emb = self.encoder.encode([f.text for f in fragments]) @ self._concept_vecs.T
        lex = [[(self._lexical(f, c, ("name", "display_name")), self._lexical(f, c, ("alias", "role")))
                for c in self.concepts] for f in fragments]
        # ancres : tables des concepts reconnus exactement (nom ou alias) par chaque fragment
        anchors_by_frag = [{t for c, (a, b) in zip(self.concepts, row) if a or b for t in c.tables} for row in lex]
        out = []
        for i, f in enumerate(fragments):
            others = set().union(*(anchors_by_frag[j] for j, g in enumerate(fragments)
                                   if j != i and (g.end <= f.start or g.start >= f.end))) if fragments else set()
            scored = []
            for k, c in enumerate(self.concepts):
                comps: dict[str, float | None] = {
                    "lexical": lex[i][k][0], "synonym": lex[i][k][1], "orthographic": round(self._orthographic(f, c), 4),
                    "embedding": None if emb is None else round(max(float(emb[i, k]), 0.0), 4),
                    "structural": self._structural(c, others),
                }
                scored.append((self._combine(comps), c, comps))
            scored.sort(key=lambda x: -x[0])
            best = [{"concept": c.to_dict(), "score": round(s, 4), "components": comps}
                    for s, c, comps in scored[:top_k] if s >= min_score]
            if not best:
                continue
            margin = round(best[0]["score"] - best[1]["score"], 4) if len(best) > 1 else None
            out.append({"fragment": f.text, "start": f.start, "end": f.end, "candidates": best, "margin": margin,
                        "close_call": margin is not None and margin < 0.05})
        return out

    def search(self, text: str, tokens: Sequence[Any] | None = None, top_k: int = 5,
               min_score: float = 0.45, max_n: int = 3, stop_words: Iterable[str] = ()) -> list[dict[str, Any]]:
        """Fragments de la question dont le meilleur concept atteint `min_score`, du plus fiable au moins fiable."""
        frags = question_fragments(text, tokens, max_n, stop_words)
        res = [r for r in self.score_fragments(frags, top_k) if r["candidates"][0]["score"] >= min_score]
        # un fragment inclus dans un fragment plus long au même meilleur concept est redondant
        keep = []
        for r in res:
            top = r["candidates"][0]["concept"]["id"]
            if any(o is not r and o["start"] <= r["start"] and r["end"] <= o["end"] and (o["end"] - o["start"]) >
                   (r["end"] - r["start"]) and o["candidates"][0]["concept"]["id"] == top for o in res):
                continue
            keep.append(r)
        keep.sort(key=lambda r: (-r["candidates"][0]["score"], r["start"]))
        return keep

    def rank(self, phrase: str, targets: Sequence[str]) -> dict[str, Any]:
        """Classement de concepts cibles pour une phrase (sondes du benchmark). Cibles hors schéma ignorées."""
        ids = {c.id: c for c in self.concepts}
        known = [t for t in targets if t in ids]
        frag = Fragment(phrase, 0, len(phrase), None)
        res = self.score_fragments([frag], top_k=len(self.concepts))
        scores = {c["concept"]["id"]: c["score"] for c in res[0]["candidates"]} if res else {}
        ranking = sorted(known, key=lambda t: -scores.get(t, 0.0))
        return {"scores": {t: scores.get(t, 0.0) for t in known}, "ranking": ranking,
                "ignored": [t for t in targets if t not in ids]}
