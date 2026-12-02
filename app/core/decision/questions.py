"""Questions synthétiques en français générées à partir d'un schéma (jeu d'entraînement/évaluation des modèles de décision).

Les questions sont écrites avec les alias et les valeurs d'exemple du schéma : elles ne présument aucun nom de
table. Elles ne portent aucune étiquette de vérité : la dérivation attendue vient d'un modèle enseignant
(`HeuristicDecisionModel`), voir `dataset.py`.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable

from ...schema.model import Attribute, Entity, Schema

NUMERIC = ("INTEGER", "FLOAT")
CMP = [("supérieur à", "GT"), ("plus de", "GT"), ("inférieur à", "LT"), ("moins de", "LT"), ("au moins", "GTE"),
       ("au plus", "LTE")]
AGGS = [("la moyenne", "AVG"), ("le total", "SUM"), ("le maximum", "MAX"), ("le minimum", "MIN")]
DATES = ["depuis janvier", "le mois dernier", "depuis mars", "depuis février"]


@dataclass(frozen=True)
class SyntheticQuestion:
    text: str
    template: str
    deep: bool  # True : dérivation attendue plus profonde (deux conditions, agrégat + filtre, regroupement)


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


class QuestionFactory:
    def __init__(self, schema: Schema, seed: int = 0):
        self.schema = schema
        self.rng = random.Random(seed)
        self.templates: dict[str, tuple[bool, Callable[[Entity], str | None]]] = {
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

    def _dates(self, e: Entity) -> list[Attribute]:
        return self._attrs(e, lambda a: a.type in ("DATE", "DATETIME"))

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

    # -- gabarits ------------------------------------------------------------------------------------------
    def _scan(self, e: Entity) -> str:
        return self.rng.choice([f"Affiche tous les {_entity_word(e)}", f"Liste les {_entity_word(e)}",
                                f"Quels sont les {_entity_word(e)} ?"])

    def _filter_text(self, e: Entity) -> str | None:
        attrs = self._text_with_examples(e)
        if not attrs:
            return None
        a = self.rng.choice(attrs)
        return f"Quels {_entity_word(e)} ont {_word(a)} égal à {self.rng.choice(a.examples)} ?"

    def _filter_implicit(self, e: Entity) -> str | None:
        attrs = self._text_with_examples(e)
        if not attrs:
            return None
        a = self.rng.choice(attrs)
        return f"Affiche les {_entity_word(e)} dont {_word(a)} est {self.rng.choice(a.examples)}"

    def _compare(self, e: Entity) -> str | None:
        attrs = self._numeric(e)
        if not attrs:
            return None
        a = self.rng.choice(attrs)
        phrase, _ = self.rng.choice(CMP)
        return f"Quels {_entity_word(e)} ont {_word(a)} {phrase} {self._num_text(a, self._threshold(a))} ?"

    def _aggregate(self, e: Entity) -> str | None:
        attrs = self._numeric(e)
        if not attrs:
            return None
        a = self.rng.choice(attrs)
        word, _ = self.rng.choice(AGGS)
        return f"Quel est {word} de {_word(a)} des {_entity_word(e)} ?" if word.startswith("le ") else \
            f"Quelle est {word} de {_word(a)} des {_entity_word(e)} ?"

    def _count(self, e: Entity) -> str:
        return f"Combien de {_entity_word(e)} y a-t-il ?"

    def _date_range(self, e: Entity) -> str | None:
        if not self._dates(e):
            return None
        return f"Affiche les {_entity_word(e)} {self.rng.choice(DATES)}"

    def _aggregate_date(self, e: Entity) -> str | None:
        attrs = self._numeric(e)
        if not attrs or not self._dates(e):
            return None
        a = self.rng.choice(attrs)
        return f"Quelle est la moyenne de {_word(a)} des {_entity_word(e)} {self.rng.choice(DATES)} ?"

    def _compare_date(self, e: Entity) -> str | None:
        attrs = [a for a in self._numeric(e) if a.semantic_type == "MONEY"]
        if not attrs or not self._dates(e):
            return None
        a = self.rng.choice(attrs)
        return (f"Affiche les {_entity_word(e)} de plus de {_money(self._threshold(a), self.rng)} "
                f"{self.rng.choice(DATES)}")

    def _text_compare(self, e: Entity) -> str | None:
        texts, nums = self._text_with_examples(e), self._numeric(e)
        if not texts or not nums:
            return None
        t, n = self.rng.choice(texts), self.rng.choice(nums)
        phrase, _ = self.rng.choice(CMP[:4])
        return (f"Quels {_entity_word(e)} ont {_word(t)} égal à {self.rng.choice(t.examples)} et {_word(n)} "
                f"{phrase} {self._num_text(n, self._threshold(n))} ?")

    def _group_count(self, e: Entity) -> str | None:
        attrs = self._text_with_examples(e)
        if not attrs:
            return None
        return f"Combien de {_entity_word(e)} par {_word(self.rng.choice(attrs))} ?"

    def _filter_or(self, e: Entity) -> str | None:
        attrs = [a for a in self._text_with_examples(e) if len(set(a.examples)) >= 2]
        if not attrs:
            return None
        a = self.rng.choice(attrs)
        v1, v2 = self.rng.sample(sorted(set(map(str, a.examples))), 2)
        return self.rng.choice([f"Affiche les {_entity_word(e)} dont {_word(a)} est {v1} ou {v2}",
                                f"Quels {_entity_word(e)} ont {_word(a)} égal à {v1} ou à {v2} ?"])

    def _between(self, e: Entity) -> str | None:
        attrs = self._numeric(e)
        if not attrs:
            return None
        a = self.rng.choice(attrs)
        lo = self._threshold(a)
        return f"Quels {_entity_word(e)} ont {_word(a)} entre {self._num_text(a, lo)} et {self._num_text(a, lo * 2)} ?"

    def _group_aggregate(self, e: Entity) -> str | None:
        texts, nums = self._text_with_examples(e), self._numeric(e)
        if not texts or not nums:
            return None
        word, _ = self.rng.choice(AGGS)
        verb = "Quel est" if word.startswith("le ") else "Quelle est"
        return f"{verb} {word} de {_word(self.rng.choice(nums))} des {_entity_word(e)} par {_word(self.rng.choice(texts))} ?"

    def _filter_neq(self, e: Entity) -> str | None:
        attrs = self._text_with_examples(e)
        if not attrs:
            return None
        a = self.rng.choice(attrs)
        return f"Quels {_entity_word(e)} ont {_word(a)} différent de {self.rng.choice(a.examples)} ?"

    def _arithmetic(self, e: Entity) -> str:
        a, b = self.rng.randint(2, 99), self.rng.randint(2, 99)
        op = self.rng.choice(["plus", "moins", "fois"])
        return self.rng.choice([f"Combien font {a} {op} {b} ?", f"Calcule {a} {op} {b}"])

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
            is_deep, fn = self.templates[name]
            e = self.rng.choice(self.schema.entities)
            text = fn(e)
            if not text or text in seen:
                continue
            if typos and self.rng.random() < typos:
                text = self._typo(text)
            seen.add(text)
            out.append(SyntheticQuestion(text, name, is_deep))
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
