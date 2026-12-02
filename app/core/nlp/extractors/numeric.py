"""Extracteurs numériques : entiers, décimaux, pourcentages, montants, quantités, durées."""
from __future__ import annotations

import regex

from ..document import Document, ExtractionContext
from ..models import SymbolCandidate
from ..normalization.numbers import NumberSpan
from ..normalization.units import QUANTITY_RE, TIME_RE, normalize_duration, pint_unit, time_unit
from .base import BaseExtractor, numbers_of

_PERCENT = {
    "fr": regex.compile(r"\s*(?P<s>%|pour[- ]?cent(?:s|age)?|pct)(?![\w])", regex.IGNORECASE),
    "en": regex.compile(r"\s*(?P<s>%|per[- ]?cent|percent(?:age)?|pct)(?![\w])", regex.IGNORECASE),
}
# devise : symbole ou nom ; « pounds » seul est une unité de masse, pas une devise
_CURRENCY_AFTER = regex.compile(
    r"\s*(?P<c>€|eur(?:os?)?|euros?|\$|usd|us dollars?|dollars?|£|gbp|livres? sterling|pounds? sterling)(?![\w])",
    regex.IGNORECASE)
_CURRENCY_BEFORE = regex.compile(r"(?P<c>€|\$|£)\s*$")
_ISO_CURRENCY = {"€": "EUR", "eur": "EUR", "euro": "EUR", "euros": "EUR", "$": "USD", "usd": "USD", "dollar": "USD",
                 "dollars": "USD", "us dollar": "USD", "us dollars": "USD", "£": "GBP", "gbp": "GBP",
                 "livre sterling": "GBP", "livres sterling": "GBP", "pound sterling": "GBP",
                 "pounds sterling": "GBP"}


def _alt_candidates(doc: Document, n: NumberSpan, _unused, want_integer: bool, name: str):
    a, b = doc.original_span(n.start, n.end)
    main_id = f"INTEGER:{a}-{b}:IntegerExtractor" if n.is_integer else f"DECIMAL:{a}-{b}:DecimalExtractor"
    for k, alt in enumerate(n.alternatives):
        v = alt["value"]
        if isinstance(v, int) != want_integer:
            continue
        yield doc.candidate(
            type="INTEGER" if want_integer else "DECIMAL", start=n.start, end=n.end, normalized_value=v,
            source="babel", extractor=name, status="hypothesis", suffix=f"#alt{k}",
            metadata={"alternative_of": main_id, "alternative": True, "reading": alt["reading"],
                      "method": n.method})


class IntegerExtractor(BaseExtractor):
    name = "IntegerExtractor"
    produces = ("INTEGER",)
    description = "Entiers en chiffres ou en lettres (text2num), séparateurs de milliers (Babel)."

    def extract(self, document: Document, context: ExtractionContext) -> list[SymbolCandidate]:
        out: list[SymbolCandidate] = []
        for n in numbers_of(document, context):
            if n.is_integer:
                c = document.candidate(
                    type="INTEGER", start=n.start, end=n.end, normalized_value=int(n.value),
                    source="text2num" if n.kind == "words" else "regex", extractor=self.name,
                    status="hypothesis" if n.alternatives else "certain", metadata={"kind": n.kind, "method": n.method})
                out.append(c)
                out.extend(_alt_candidates(document, n, None, True, self.name))
            else:
                out.extend(_alt_candidates(document, n, None, True, self.name))
        return out


class DecimalExtractor(BaseExtractor):
    name = "DecimalExtractor"
    produces = ("DECIMAL",)
    description = "Décimaux (virgule ou point selon la langue) et fractions."

    def extract(self, document: Document, context: ExtractionContext) -> list[SymbolCandidate]:
        out: list[SymbolCandidate] = []
        for n in numbers_of(document, context):
            if not n.is_integer:
                c = document.candidate(
                    type="DECIMAL", start=n.start, end=n.end, normalized_value=float(n.value),
                    source="regex" if n.kind != "words" else "text2num", extractor=self.name,
                    status="hypothesis" if n.alternatives else "certain",
                    metadata={"kind": n.kind, "method": n.method, **n.details})
                out.append(c)
                out.extend(_alt_candidates(document, n, None, False, self.name))
            else:
                out.extend(_alt_candidates(document, n, None, False, self.name))
        return out


class PercentageExtractor(BaseExtractor):
    name = "PercentageExtractor"
    produces = ("PERCENT",)
    description = "Pourcentages (« 15 % », « 15 pour cent »)."

    def extract(self, document: Document, context: ExtractionContext) -> list[SymbolCandidate]:
        out = []
        pat = _PERCENT.get(context.language, _PERCENT["fr"])
        for n in numbers_of(document, context):
            m = pat.match(document.text, n.end)
            if m:
                out.append(document.candidate(
                    type="PERCENT", start=n.start, end=m.end(), normalized_value={"percent": n.value,
                                                                                 "ratio": round(n.value / 100, 12)},
                    source="regex", extractor=self.name, metadata={"number_kind": n.kind}))
        return out


class MoneyExtractor(BaseExtractor):
    name = "MoneyExtractor"
    produces = ("MONEY",)
    description = "Montants avec devise (symbole ou nom) ; devise normalisée en code ISO 4217."

    def extract(self, document: Document, context: ExtractionContext) -> list[SymbolCandidate]:
        out = []
        for n in numbers_of(document, context):
            m = _CURRENCY_AFTER.match(document.text, n.end)
            start, end, cur = n.start, n.end, None
            if m:
                end, cur = m.end(), m.group("c")
            else:
                b = _CURRENCY_BEFORE.search(document.text[: n.start])
                if b:
                    start, cur = b.start(), b.group("c")
            if cur is None:
                continue
            out.append(document.candidate(
                type="MONEY", start=start, end=end,
                normalized_value={"amount": n.value, "currency": _ISO_CURRENCY.get(cur.lower(), cur.upper())},
                source="regex", extractor=self.name, metadata={"currency_text": cur, "number_kind": n.kind}))
        return out


class QuantityExtractor(BaseExtractor):
    name = "QuantityExtractor"
    produces = ("QUANTITY",)
    description = "Quantités physiques (poids, longueur, volume, température...) normalisées avec Pint."

    def extract(self, document: Document, context: ExtractionContext) -> list[SymbolCandidate]:
        out = []
        text = document.text
        for n in numbers_of(document, context):
            m = QUANTITY_RE.match(text, n.end + _gap(text, n.end))
            if not m:
                continue
            unit = pint_unit(m.group("unit"))
            if unit is None or (len(m.group("unit")) == 1 and m.start() != n.end):
                continue
            from ..normalization.units import dimension_of

            out.append(document.candidate(
                type="QUANTITY", start=n.start, end=m.end(), source="pint", extractor=self.name,
                normalized_value={"value": n.value, "unit": unit, "dimension": dimension_of(unit)},
                metadata={"unit_text": m.group("unit"), "number_kind": n.kind}))
        return out


class DurationExtractor(BaseExtractor):
    name = "DurationExtractor"
    produces = ("DURATION",)
    description = "Durées (« 3 jours », « deux semaines »), avec forme ISO 8601 et secondes (Pint)."

    def extract(self, document: Document, context: ExtractionContext) -> list[SymbolCandidate]:
        out = []
        text = document.text
        for n in numbers_of(document, context):
            m = TIME_RE.match(text, n.end + _gap(text, n.end))
            if not m:
                continue
            unit = time_unit(m.group("unit"))
            if unit is None or (len(m.group("unit")) == 1 and m.start() != n.end):
                continue
            out.append(document.candidate(
                type="DURATION", start=n.start, end=m.end(), normalized_value=normalize_duration(n.value, unit),
                source="pint", extractor=self.name, metadata={"unit_text": m.group("unit")}))
        return out


def _gap(text: str, pos: int) -> int:
    k = 0
    while pos + k < len(text) and text[pos + k] == " ":
        k += 1
    return k
