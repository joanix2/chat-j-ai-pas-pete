"""Liaison langage naturel -> schéma : tables, attributs, concepts métier et valeurs connues.

Méthodes, par ordre de fiabilité : `exact` (nom ou nom d'affichage), `alias`, `lemma` (singulier ou lemme
spaCy), `levenshtein` (distance de Levenshtein <= 1, RapidFuzz) et `fuzzy` (ratio RapidFuzz). Seules les deux
dernières sont des hypothèses et portent un score de similarité, fourni par RapidFuzz.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rapidfuzz import fuzz, process
from rapidfuzz.distance import Levenshtein

from ...schema.model import Schema
from .document import WTok
from .models import SchemaLink
from .normalization.text import fold, singular


@dataclass(frozen=True)
class Term:
    text: str
    norm: str  # forme pliée (minuscules, sans accents)
    key: str  # forme pliée et singularisée, mot à mot
    kind: str  # table | attribute | concept
    target: str  # `Table`, `Table.column` ou nom de concept
    origin: str  # name | display_name | alias | description
    table: str | None = None
    data: tuple[tuple[str, Any], ...] = ()


PK_ALIASES = ("identifiant", "numéro", "id")


def _key(text: str) -> str:
    return " ".join(singular(w) for w in fold(text).replace("_", " ").split())


class SchemaLinker:
    def __init__(self, schema: Schema, values: dict[str, list[Any]] | None = None, use_descriptions: bool = False,
                 levenshtein_max: int = 1, fuzzy_ratio: float = 86.0) -> None:
        self.schema = schema
        self.use_descriptions = use_descriptions
        self.levenshtein_max = levenshtein_max
        self.fuzzy_ratio = fuzzy_ratio
        self.terms: list[Term] = []
        self.values: dict[str, list[tuple[str, Any]]] = {}  # forme pliée -> [(Table.col, valeur)]
        self._build(values or {})
        self._by_norm: dict[str, list[Term]] = {}
        self._by_key: dict[str, list[Term]] = {}
        for t in self.terms:
            self._by_norm.setdefault(t.norm, []).append(t)
            self._by_key.setdefault(t.key, []).append(t)

    # -- construction -----------------------------------------------------------------------------
    def _add(self, text: str, kind: str, target: str, origin: str, table: str | None = None, **data: Any) -> None:
        text = (text or "").strip()
        if len(text) < 2:
            return
        self.terms.append(Term(text, fold(text).replace("_", " "), _key(text), kind, target, origin, table,
                               tuple(data.items())))

    def _build(self, extra_values: dict[str, list[Any]]) -> None:
        for e in self.schema.entities:
            self._add(e.name, "table", e.name, "name")
            self._add(e.display_name, "table", e.name, "display_name")
            for a in e.aliases:
                self._add(a, "table", e.name, "alias")
            for at in e.attributes:
                q = f"{e.name}.{at.name}"
                data = {"type": at.type, "semantic_type": at.semantic_type, "unit": at.unit}
                self._add(at.name, "attribute", q, "name", e.name, **data)
                self._add(at.display_name, "attribute", q, "display_name", e.name, **data)
                for a in at.aliases:
                    self._add(a, "attribute", q, "alias", e.name, **data)
                if at.primary_key:  # vocabulaire générique des identifiants techniques
                    for a in PK_ALIASES:
                        self._add(a, "attribute", q, "alias", e.name, **data)
                for ex in at.examples:
                    self._add_value(q, ex)
        for r in self.schema.relationships:
            data = {"source_table": r.source, "source_attribute": r.source_attribute, "target_table": r.target,
                    "target_attribute": r.target_attribute, "role": r.role}
            if r.role:
                self._add(r.role, "relationship", r.label, "role", r.target, **data)
            for a in r.aliases:
                self._add(a, "relationship", r.label, "alias", r.target, **data)
        for c in self.schema.concepts:
            self._add(c.name, "concept", c.name, "name")
            self._add(c.display_name, "concept", c.name, "display_name")
            for a in c.aliases:
                self._add(a, "concept", c.name, "alias")
        for q, vals in extra_values.items():
            for v in vals:
                self._add_value(q, v)

    def _add_value(self, qualified: str, value: Any) -> None:
        # codes courts (« CV », « BK ») admis : leur reconnaissance exige la même casse (voir find_values)
        if isinstance(value, str) and len(value.strip()) >= 2 and not value.replace(".", "").isdigit():
            self.values.setdefault(fold(value), [])
            if (qualified, value) not in self.values[fold(value)]:
                self.values[fold(value)].append((qualified, value))

    # -- vocabulaire pour la correction orthographique -----------------------------------------------
    def vocabulary(self) -> dict[str, tuple[str, str]]:
        """forme pliée -> (forme affichée, source) ; mots du schéma et des valeurs connues (calculé une fois)."""
        if getattr(self, "_vocabulary", None) is None:
            self._vocabulary = self._build_vocabulary()
        return self._vocabulary

    def _build_vocabulary(self) -> dict[str, tuple[str, str]]:
        vocab: dict[str, tuple[str, str]] = {}

        def add(word: str, source: str) -> None:
            w = fold(word)
            if len(w) < 3 or not w.isalpha():
                return
            vocab.setdefault(w, (word, source))
            if not w.endswith("s"):
                vocab.setdefault(w + "s", (word + "s", source))

        for t in self.terms:
            for w in t.text.replace("_", " ").split():
                add(w, "schema")
        for _norm, entries in self.values.items():
            for _q, v in entries:
                for w in str(v).split():
                    add(w, "values")
        return vocab

    # -- liaison -------------------------------------------------------------------------------------
    def link(self, tokens: list[WTok], max_ngram: int = 4) -> list[SchemaLink]:
        content = [t for t in tokens if not t.is_punct and not t.is_space]
        found: dict[tuple[int, int, str, str], SchemaLink] = {}
        for i in range(len(content)):
            for n in range(min(max_ngram, len(content) - i), 0, -1):
                window = content[i:i + n]
                if any(window[k + 1].start - window[k].end > 1 for k in range(n - 1)):
                    continue  # le fragment doit être contigu (au plus une espace)
                if window[0].like_num and n == 1:
                    continue
                for link in self._match(window):
                    key = (link.start, link.end, link.kind, link.target)
                    old = found.get(key)
                    if old is None or _rank(link.method) < _rank(old.method):
                        found[key] = link
        links = list(found.values())
        links = self._drop_included(links)
        links += self.find_values(content)
        links.sort(key=lambda l: (l.start, -l.end, l.target))
        for k, l in enumerate(links):
            l.id = f"link:{k}:{l.kind}:{l.target}"
        return links

    def _match(self, window: list[WTok]) -> list[SchemaLink]:
        surface = " ".join(t.text for t in window)
        f = fold(surface)
        key = " ".join(singular(w) for w in f.split())
        lemma_key = " ".join(singular(fold(t.lemma or t.text)) for t in window)
        start, end = window[0].start, window[-1].end
        out: list[SchemaLink] = []

        def mk(term: Term, method: str, sim: float | None = None) -> SchemaLink:
            status = "certain" if method in ("exact", "alias", "lemma") else "hypothesis"
            md = {"origin": term.origin, "table": term.table or (term.target if term.kind == "table" else None),
                  **dict(term.data)}
            return SchemaLink(id="", kind=term.kind, target=term.target, start=start, end=end,  # type: ignore[arg-type]
                              raw_text=surface, method=method, similarity=sim, matched_term=term.text,
                              status=status, metadata=md)  # type: ignore[arg-type]

        for term in self._by_norm.get(f, []):
            out.append(mk(term, "alias" if term.origin == "alias" else "exact"))
        if not out:
            seen: set[Term] = set()
            for k in (key, lemma_key):
                for term in self._by_key.get(k, []):
                    if term not in seen:
                        seen.add(term)
                        out.append(mk(term, "alias" if term.origin == "alias" else "lemma"))
        # un nom propre (majuscule hors début de phrase : « Paris ») n'est jamais rapproché approximativement d'un
        # terme du schéma (« Paris » ~ « prix ») : c'est une valeur, au mieux reconnue par le gazetteer
        proper = any(t.i > 0 and t.text[:1].isupper() and not t.text.isupper() for t in window)
        if not out and not proper and len(window) <= 2 and not any(t.is_stop for t in window) and len(f) >= 5 \
                and f.replace(" ", "").isalpha():
            keys = list(self._by_key)
            for cand in process.extract(key, keys, scorer=Levenshtein.distance, score_cutoff=self.levenshtein_max,
                                        limit=3):
                sim = Levenshtein.normalized_similarity(key, cand[0])
                out.extend(mk(t, "levenshtein", round(sim, 4)) for t in self._by_key[cand[0]])
            if not out and len(f) >= 7:
                for cand in process.extract(key, keys, scorer=fuzz.ratio, score_cutoff=self.fuzzy_ratio, limit=2):
                    out.extend(mk(t, "fuzzy", round(cand[1] / 100, 4)) for t in self._by_key[cand[0]])
        return out

    @staticmethod
    def _drop_included(links: list[SchemaLink]) -> list[SchemaLink]:
        keep = []
        for l in links:
            if any(o is not l and o.target == l.target and o.kind == l.kind and o.start <= l.start and l.end <= o.end
                   and (o.end - o.start) > (l.end - l.start) for o in links):
                continue
            keep.append(l)
        return keep

    def find_values(self, tokens: list[WTok]) -> list[SchemaLink]:
        """Valeurs connues (exemples du schéma, base de données) retrouvées dans le texte."""
        content = [t for t in tokens if not t.is_punct and not t.is_space]
        out: list[SchemaLink] = []
        used: list[tuple[int, int]] = []
        for n in (3, 2, 1):
            for i in range(len(content) - n + 1):
                window = content[i:i + n]
                if any(window[k + 1].start - window[k].end > 1 for k in range(n - 1)):
                    continue
                s, e = window[0].start, window[-1].end
                if any(not (e <= a or s >= b) for a, b in used):
                    continue
                surface = " ".join(t.text for t in window)
                entries = self.values.get(fold(surface))
                method, sim = "exact", None
                if entries is None and len(surface) >= 6 and surface.replace(" ", "").isalpha():
                    near = process.extractOne(fold(surface), list(self.values), scorer=Levenshtein.distance,
                                              score_cutoff=1)
                    if near:
                        entries, method = self.values[near[0]], "levenshtein"
                        sim = round(Levenshtein.normalized_similarity(fold(surface), near[0]), 4)
                if entries and (len(surface) <= 3 or (n == 1 and window[0].is_stop)):
                    # « are » n'est pas le code pays « ARE » : un mot court ou vide ne vaut valeur qu'à casse égale
                    entries = [(q, v) for q, v in entries if str(v).strip() == surface]
                if not entries:
                    continue
                used.append((s, e))
                for q, v in entries:
                    out.append(SchemaLink(
                        id="", kind="value", target=q, start=s, end=e, raw_text=surface, method=method,
                        similarity=sim, matched_term=str(v), status="certain" if method == "exact" else "hypothesis",
                        metadata={"value": v, "table": q.split(".")[0]}))
        return out


def _rank(method: str) -> int:
    return {"exact": 0, "alias": 1, "lemma": 2, "levenshtein": 3, "fuzzy": 4, "metadata": 5}.get(method, 9)
