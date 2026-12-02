"""Questions synthétiques en français **accompagnées de leur programme attendu**, générées à partir d'un schéma.

Chaque gabarit écrit la question avec les alias et les valeurs d'exemple du schéma, et construit en même temps l'AST
attendu au format du corpus (`Scan`, `Filter`, `Equal`, `Aggregate`, `GroupBy`...), ou la valeur attendue pour un
calcul. Les étiquettes de décision s'en déduisent par l'oracle (`oracle.py`) : aucun modèle enseignant n'intervient.
Une question dont l'AST attendu n'est pas atteignable par la grammaire (lecture différente de l'analyse
linguistique) est écartée et comptée, jamais réétiquetée.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date
from typing import Any, Callable

from ...schema.model import Attribute, Entity, Schema

NUMERIC = ("INTEGER", "FLOAT")
CMP = [("supérieur à", "GreaterThan"), ("plus de", "GreaterThan"), ("inférieur à", "LessThan"),
       ("moins de", "LessThan"), ("au moins", "GreaterEqual"), ("au plus", "LessEqual")]
AGGS = [("la moyenne", "Avg"), ("le total", "Sum"), ("le maximum", "Max"), ("le minimum", "Min")]
MONTHS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre", "novembre",
          "décembre"]
Gold = dict[str, Any]


@dataclass(frozen=True)
class SyntheticQuestion:
    text: str
    template: str
    deep: bool  # True : dérivation attendue plus profonde (deux conditions, agrégat + filtre, regroupement)
    gold: Gold | None = None  # AST attendu (format du corpus)
    value: float | None = None  # valeur attendue (calcul)

    @property
    def grammar(self) -> str:
        return "arithmetic_input" if self.value is not None else "relational_input"


_AGG_WORDS = {"total", "moyen", "moyenne", "maximum", "minimum", "somme", "nombre", "max", "min"}


def _word(a: Attribute) -> str:
    """Mot désignant l'attribut, hors mots du lexique d'agrégation (« total » désignerait SUM)."""
    words = [w for w in ([a.display_name.lower()] if a.display_name else []) + [x.lower() for x in a.aliases]
             if len(w) >= 3 and " " not in w and w not in _AGG_WORDS]
    return min(words, key=len) if words else a.name


def _entity_word(e: Entity) -> str:
    plural = [x for x in e.aliases if x.lower().endswith("s")]
    return (plural[0] if plural else e.display_name or e.name).lower()


def _plain(a: Attribute) -> bool:
    return not a.primary_key and not a.name.endswith("_id")


def _money(n: int, rng: random.Random) -> str:
    return rng.choice([f"{n} €", f"{n} euros"])


# -- AST au format du corpus -----------------------------------------------------------------------------------------
def scan(e: Entity) -> Gold:
    return {"op": "Scan", "args": [e.name]}


def attr(e: Entity, a: Attribute) -> Gold:
    return {"op": "Attribute", "args": [e.name, a.name]}


def lit(v: Any) -> Gold:
    return {"op": "Literal", "args": [v]}


def cmp(op: str, e: Entity, a: Attribute, v: Any) -> Gold:
    return {"op": op, "args": [attr(e, a), lit(v)]}


def both(x: Gold, y: Gold) -> Gold:
    return {"op": "And", "args": [x, y]}


def filt(e: Entity, pred: Gold) -> Gold:
    return {"op": "Filter", "args": [scan(e), pred]}


def agg(fn: str, e: Entity | None = None, a: Attribute | None = None) -> Gold:
    return {"op": fn, "args": ["*" if a is None or e is None else attr(e, a)]}


class QuestionFactory:
    def __init__(self, schema: Schema, seed: int = 0, reference_date: date | None = None):
        self.schema = schema
        self.rng = random.Random(seed)
        self.ref = reference_date or date.today()
        self.templates: dict[str, tuple[bool, Callable[[Entity], SyntheticQuestion | None]]] = {
            "scan": (False, self._scan), "filter_text": (False, self._filter_text),
            "filter_implicit": (False, self._filter_implicit), "compare": (False, self._compare),
            "aggregate": (False, self._aggregate), "count": (False, self._count),
            "date_range": (False, self._date_range), "aggregate_date": (True, self._aggregate_date),
            "compare_date": (True, self._compare_date), "text_compare": (True, self._text_compare),
            "group_count": (True, self._group_count), "filter_or": (True, self._filter_or),
            "between": (False, self._between), "group_aggregate": (True, self._group_aggregate),
            "filter_neq": (False, self._filter_neq), "arithmetic": (False, self._arithmetic),
        }

    # -- sélecteurs ----------------------------------------------------------------------------------------
    def _attrs(self, e: Entity, pred: Callable[[Attribute], bool]) -> list[Attribute]:
        return [a for a in e.attributes if _plain(a) and pred(a)]

    def _text_with_examples(self, e: Entity) -> list[Attribute]:
        return self._attrs(e, lambda a: a.type == "TEXT" and bool(a.examples))

    def _numeric(self, e: Entity) -> list[Attribute]:
        return self._attrs(e, lambda a: a.type in NUMERIC)

    def _date(self, e: Entity) -> Attribute | None:
        """L'unique colonne de date de l'entité (sinon la question ne dirait pas laquelle filtrer)."""
        dates = self._attrs(e, lambda a: a.type in ("DATE", "DATETIME"))
        return dates[0] if len(dates) == 1 else None

    def _threshold(self, a: Attribute) -> int:
        if a.semantic_type == "MONEY":
            return self.rng.choice([50, 100, 150, 200, 250, 300, 500, 1000])
        if a.semantic_type == "QUANTITY":
            return self.rng.choice([1, 2, 3, 5])
        return self.rng.choice([10, 20, 30, 40, 50, 100, 200, 300])

    def _num_text(self, a: Attribute, n: int) -> str:
        if a.semantic_type == "MONEY":
            return _money(n, self.rng)
        if a.semantic_type == "QUANTITY" and a.unit:
            return f"{n} {'kilogrammes' if a.unit == 'kg' else a.unit}"
        return str(n)

    def _period(self, e: Entity, a: Attribute) -> tuple[str, Gold]:
        """Expression de date relative et prédicat attendu (bornes demi-ouvertes, date de référence `self.ref`)."""
        ref = self.ref
        if self.rng.random() < 0.3:
            first = date(ref.year, ref.month, 1)
            prev = date(first.year - (first.month == 1), 12 if first.month == 1 else first.month - 1, 1)
            return "le mois dernier", both(cmp("GreaterEqual", e, a, prev.isoformat()),
                                          cmp("LessThan", e, a, first.isoformat()))
        m = self.rng.randint(1, ref.month)  # mois déjà commencé cette année : « depuis mars » = depuis le 1er mars
        return f"depuis {MONTHS[m - 1]}", cmp("GreaterEqual", e, a, date(ref.year, m, 1).isoformat())

    def _q(self, text: str, name: str, gold: Gold | None = None, value: float | None = None) -> SyntheticQuestion:
        return SyntheticQuestion(text, name, self.templates[name][0], gold, value)

    # -- gabarits ------------------------------------------------------------------------------------------
    def _scan(self, e: Entity) -> SyntheticQuestion:
        text = self.rng.choice([f"Affiche tous les {_entity_word(e)}", f"Liste les {_entity_word(e)}",
                                f"Quels sont les {_entity_word(e)} ?"])
        return self._q(text, "scan", scan(e))

    def _filter_text(self, e: Entity) -> SyntheticQuestion | None:
        attrs = self._text_with_examples(e)
        if not attrs:
            return None
        a = self.rng.choice(attrs)
        v = self.rng.choice(a.examples)
        return self._q(f"Quels {_entity_word(e)} ont {_word(a)} égal à {v} ?", "filter_text",
                       filt(e, cmp("Equal", e, a, v)))

    def _filter_implicit(self, e: Entity) -> SyntheticQuestion | None:
        attrs = self._text_with_examples(e)
        if not attrs:
            return None
        a = self.rng.choice(attrs)
        v = self.rng.choice(a.examples)
        return self._q(f"Affiche les {_entity_word(e)} dont {_word(a)} est {v}", "filter_implicit",
                       filt(e, cmp("Equal", e, a, v)))

    def _compare(self, e: Entity) -> SyntheticQuestion | None:
        attrs = self._numeric(e)
        if not attrs:
            return None
        a = self.rng.choice(attrs)
        phrase, op = self.rng.choice(CMP)
        n = self._threshold(a)
        return self._q(f"Quels {_entity_word(e)} ont {_word(a)} {phrase} {self._num_text(a, n)} ?", "compare",
                       filt(e, cmp(op, e, a, n)))

    def _aggregate(self, e: Entity) -> SyntheticQuestion | None:
        attrs = self._numeric(e)
        if not attrs:
            return None
        a = self.rng.choice(attrs)
        word, fn = self.rng.choice(AGGS)
        verb = "Quel est" if word.startswith("le ") else "Quelle est"
        return self._q(f"{verb} {word} de {_word(a)} des {_entity_word(e)} ?", "aggregate",
                       {"op": "Aggregate", "args": [scan(e), agg(fn, e, a)]})

    def _count(self, e: Entity) -> SyntheticQuestion:
        return self._q(f"Combien de {_entity_word(e)} y a-t-il ?", "count",
                       {"op": "Aggregate", "args": [scan(e), agg("Count")]})

    def _date_range(self, e: Entity) -> SyntheticQuestion | None:
        d = self._date(e)
        if d is None:
            return None
        phrase, pred = self._period(e, d)
        return self._q(f"Affiche les {_entity_word(e)} {phrase}", "date_range", filt(e, pred))

    def _aggregate_date(self, e: Entity) -> SyntheticQuestion | None:
        attrs, d = self._numeric(e), self._date(e)
        if not attrs or d is None:
            return None
        a = self.rng.choice(attrs)
        phrase, pred = self._period(e, d)
        return self._q(f"Quelle est la moyenne de {_word(a)} des {_entity_word(e)} {phrase} ?", "aggregate_date",
                       {"op": "Aggregate", "args": [filt(e, pred), agg("Avg", e, a)]})

    def _compare_date(self, e: Entity) -> SyntheticQuestion | None:
        attrs, d = [a for a in self._numeric(e) if a.semantic_type == "MONEY"], self._date(e)
        if not attrs or d is None:
            return None
        a = self.rng.choice(attrs)
        n = self._threshold(a)
        phrase, pred = self._period(e, d)
        return self._q(f"Affiche les {_entity_word(e)} de plus de {_money(n, self.rng)} {phrase}", "compare_date",
                       filt(e, both(cmp("GreaterThan", e, a, n), pred)))

    def _text_compare(self, e: Entity) -> SyntheticQuestion | None:
        texts, nums = self._text_with_examples(e), self._numeric(e)
        if not texts or not nums:
            return None
        t, a = self.rng.choice(texts), self.rng.choice(nums)
        v = self.rng.choice(t.examples)
        phrase, op = self.rng.choice(CMP[:4])
        n = self._threshold(a)
        return self._q(f"Quels {_entity_word(e)} ont {_word(t)} égal à {v} et {_word(a)} {phrase} "
                       f"{self._num_text(a, n)} ?", "text_compare",
                       filt(e, both(cmp("Equal", e, t, v), cmp(op, e, a, n))))

    def _group_count(self, e: Entity) -> SyntheticQuestion | None:
        attrs = self._text_with_examples(e)
        if not attrs:
            return None
        k = self.rng.choice(attrs)
        return self._q(f"Combien de {_entity_word(e)} par {_word(k)} ?", "group_count",
                       {"op": "GroupBy", "args": [scan(e), attr(e, k), agg("Count")]})

    def _filter_or(self, e: Entity) -> SyntheticQuestion | None:
        attrs = [a for a in self._text_with_examples(e) if len(set(map(str, a.examples))) >= 2]
        if not attrs:
            return None
        a = self.rng.choice(attrs)
        v1, v2 = self.rng.sample(sorted(set(map(str, a.examples))), 2)
        text = self.rng.choice([f"Affiche les {_entity_word(e)} dont {_word(a)} est {v1} ou {v2}",
                                f"Quels {_entity_word(e)} ont {_word(a)} égal à {v1} ou à {v2} ?"])
        return self._q(text, "filter_or", filt(e, {"op": "Or", "args": [cmp("Equal", e, a, v1),
                                                                         cmp("Equal", e, a, v2)]}))

    def _between(self, e: Entity) -> SyntheticQuestion | None:
        attrs = self._numeric(e)
        if not attrs:
            return None
        a = self.rng.choice(attrs)
        lo = self._threshold(a)
        return self._q(f"Quels {_entity_word(e)} ont {_word(a)} entre {self._num_text(a, lo)} et "
                       f"{self._num_text(a, lo * 2)} ?", "between",
                       filt(e, both(cmp("GreaterEqual", e, a, lo), cmp("LessEqual", e, a, lo * 2))))

    def _group_aggregate(self, e: Entity) -> SyntheticQuestion | None:
        texts, nums = self._text_with_examples(e), self._numeric(e)
        if not texts or not nums:
            return None
        word, fn = self.rng.choice(AGGS)
        a, k = self.rng.choice(nums), self.rng.choice(texts)
        verb = "Quel est" if word.startswith("le ") else "Quelle est"
        return self._q(f"{verb} {word} de {_word(a)} des {_entity_word(e)} par {_word(k)} ?", "group_aggregate",
                       {"op": "GroupBy", "args": [scan(e), attr(e, k), agg(fn, e, a)]})

    def _filter_neq(self, e: Entity) -> SyntheticQuestion | None:
        attrs = self._text_with_examples(e)
        if not attrs:
            return None
        a = self.rng.choice(attrs)
        v = self.rng.choice(a.examples)
        return self._q(f"Quels {_entity_word(e)} ont {_word(a)} différent de {v} ?", "filter_neq",
                       filt(e, cmp("NotEqual", e, a, v)))

    def _arithmetic(self, e: Entity) -> SyntheticQuestion:
        a, b = self.rng.randint(2, 99), self.rng.randint(2, 99)
        word, value = self.rng.choice([("plus", a + b), ("moins", a - b), ("fois", a * b)])
        text = self.rng.choice([f"Combien font {a} {word} {b} ?", f"Calcule {a} {word} {b}"])
        return self._q(text, "arithmetic", value=value)

    # -- échantillonnage -----------------------------------------------------------------------------------
    def sample(self, n: int, templates: list[str] | None = None, deep: bool | None = None,
               typos: float = 0.0) -> list[SyntheticQuestion]:
        names = [t for t in (templates or list(self.templates)) if deep is None or self.templates[t][0] == deep]
        out: list[SyntheticQuestion] = []
        seen: set[str] = set()
        attempts = 0
        while len(out) < n and attempts < n * 40:
            attempts += 1
            name = self.rng.choice(names)
            fn = self.templates[name][1]
            q = fn(self.rng.choice(self.schema.entities))
            if q is None or q.text in seen:
                continue
            if typos and self.rng.random() < typos:
                q = SyntheticQuestion(self._typo(q.text), q.template, q.deep, q.gold, q.value)
            seen.add(q.text)
            out.append(q)
        return out

    def _typo(self, text: str) -> str:
        words = text.split(" ")
        cands = [i for i, w in enumerate(words) if len(w) >= 6 and w.isalpha()]
        if not cands:
            return text
        i = self.rng.choice(cands)
        w = words[i]
        j = self.rng.randrange(1, len(w) - 1)
        words[i] = w[:j] + w[j + 1:]  # lettre omise
        return " ".join(words)
