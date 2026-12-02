"""Nombres : chiffres localisés, nombres écrits en lettres (text2num), fractions.

`find_numbers` retourne des fragments avec positions dans le texte analysé ; plusieurs lectures sont
conservées quand le séparateur est ambigu (« 1,234 » vaut 1234 en anglais, 1,234 en français).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from decimal import Decimal
from typing import Any

import regex
from babel import Locale
from babel.numbers import parse_decimal
from text_to_num import text2num

# Mots-nombres : amorces de fenêtres candidates pour text2num (liste fermée, par langue).
_FR = ("zéro zero un une deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze quinze seize "
       "vingt vingts trente quarante cinquante soixante septante huitante octante nonante cent cents mille "
       "million millions milliard milliards et").split()
_EN = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
       "seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand "
       "million billion and").split()
NUMBER_WORDS = {"fr": frozenset(_FR), "en": frozenset(_EN)}
# Un seul de ces mots n'est pas un nombre (article, conjonction).
_NOT_ALONE = {"fr": {"un", "une", "et"}, "en": {"and"}}

_WORD = regex.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*", regex.UNICODE)


@lru_cache(maxsize=None)
def _digits_re(lang: str):
    group = r"[ ,]" if lang == "en" else r" "
    return regex.compile(
        rf"(?<![\w.,/])(?P<sign>-)?(?<![\w])(?P<int>\d{{1,3}}(?:{group}\d{{3}})+(?!\d)|\d+)"
        r"(?:(?P<sep>[.,])(?P<frac>\d+))?(?![\d/]|[.,]\d)")


_FRACTION = regex.compile(r"(?<![\d/.,])(\d+)/(\d+)(?![\d/])")
_FRACTION_WORDS = {
    "fr": {"un demi": (1, 2), "une moitié": (1, 2), "un tiers": (1, 3), "un quart": (1, 4), "trois quarts": (3, 4),
           "deux tiers": (2, 3)},
    "en": {"one half": (1, 2), "a half": (1, 2), "one third": (1, 3), "one quarter": (1, 4),
           "three quarters": (3, 4), "two thirds": (2, 3)},
}


@dataclass
class NumberSpan:
    start: int
    end: int
    text: str
    value: int | float
    kind: str  # digits | words | fraction
    is_integer: bool
    method: str  # regex | text2num | fraction
    alternatives: list[dict[str, Any]] = field(default_factory=list)  # lectures concurrentes
    details: dict[str, Any] = field(default_factory=dict)


def _symbols(lang: str) -> tuple[str, str]:
    sym = Locale.parse(lang).number_symbols["latn"]
    return sym["decimal"], sym["group"]


def _num(d: Decimal) -> int | float:
    return int(d) if d == d.to_integral_value() and "." not in str(d) else float(d)


def parse_digits(sign: str | None, integer: str, sep: str | None, frac: str | None, lang: str
                 ) -> tuple[int | float, list[dict[str, Any]]]:
    """Valeur principale selon la langue (Babel pour les symboles) et lectures alternatives."""
    decimal, _group = _symbols(lang)
    s = "-" if sign else ""
    grouped = regex.sub(r"[ ,]", "", integer)
    alts: list[dict[str, Any]] = []
    if sep is None or frac is None:
        if "," in integer and integer.count(",") == 1 and len(integer.split(",")[0]) <= 3:
            alts.append({"value": _num(Decimal(f"{s}{integer.replace(',', '.')}")), "reading": "séparateur décimal"})
        return _num(Decimal(s + grouped)), alts
    # `sep` est-il le séparateur décimal de la langue ?
    if sep == decimal:
        value = parse_decimal(f"{s}{grouped}{decimal}{frac}", locale=lang, strict=False)
        if len(frac) == 3 and not grouped.lstrip("0") == "":
            alts.append({"value": _num(Decimal(f"{s}{grouped}{frac}")), "reading": "séparateur de milliers"})
        return _num(value), alts
    # séparateur de l'autre langue : milliers si exactement trois chiffres (lecture principale), sinon décimal
    if len(frac) == 3:
        alts.append({"value": _num(Decimal(f"{s}{grouped}.{frac}")), "reading": "séparateur décimal"})
        return _num(Decimal(f"{s}{grouped}{frac}")), alts
    return _num(Decimal(f"{s}{grouped}.{frac}")), alts


def find_numbers(text: str, lang: str) -> list[NumberSpan]:
    out: list[NumberSpan] = []
    taken: list[tuple[int, int]] = []

    def free(a: int, b: int) -> bool:
        return all(b <= s or a >= e for s, e in taken)

    for m in _FRACTION.finditer(text):
        n, d = int(m.group(1)), int(m.group(2))
        if d:
            out.append(NumberSpan(m.start(), m.end(), m.group(0), n / d, "fraction", False, "regex",
                                  details={"numerator": n, "denominator": d}))
            taken.append((m.start(), m.end()))
    lowered = text.lower()
    for phrase, (n, d) in sorted(_FRACTION_WORDS.get(lang, {}).items(), key=lambda kv: -len(kv[0])):
        for m in regex.finditer(rf"\b{regex.escape(phrase)}\b", lowered):
            if free(m.start(), m.end()):
                out.append(NumberSpan(m.start(), m.end(), text[m.start():m.end()], n / d, "fraction", False,
                                      "lexicon", details={"numerator": n, "denominator": d}))
                taken.append((m.start(), m.end()))
    for m in _digits_re(lang).finditer(text):
        if not free(m.start(), m.end()):
            continue
        value, alts = parse_digits(m.group("sign"), m.group("int"), m.group("sep"), m.group("frac"), lang)
        # « 2 - 2 » : le signe n'est un signe de nombre qu'accolé au chiffre et précédé d'une espace/début/opérateur
        if m.group("sign") and m.start() > 0 and text[m.start() - 1].isalnum():
            continue
        out.append(NumberSpan(m.start(), m.end(), m.group(0), value, "digits", isinstance(value, int), "regex", alts))
        taken.append((m.start(), m.end()))
    out.extend(_word_numbers(text, lang, free, taken))
    return sorted(out, key=lambda n: (n.start, n.end))


def _word_numbers(text: str, lang: str, free, taken) -> list[NumberSpan]:
    vocab = NUMBER_WORDS.get(lang)
    if not vocab:
        return []
    words = [(m.group(0), m.start(), m.end()) for m in _WORD.finditer(text)]
    found: list[NumberSpan] = []
    i = 0
    while i < len(words):
        w = words[i][0].lower()
        if not any(p in vocab for p in w.split("-")):
            i += 1
            continue
        best = None
        for j in range(min(len(words), i + 9), i, -1):
            chunk = words[i:j]
            phrase = " ".join(c[0].lower() for c in chunk)
            if not all(p in vocab for c in chunk for p in c[0].lower().split("-")):
                continue
            if chunk[-1][0].lower() in _NOT_ALONE.get(lang, ()) and len(chunk) > 1:
                continue
            if len(chunk) == 1 and phrase in _NOT_ALONE.get(lang, ()):
                continue
            try:
                value = text2num(phrase, lang)
            except ValueError:
                continue
            best = (j, value)
            break
        if best is None:
            i += 1
            continue
        j, value = best
        start, end = words[i][1], words[j - 1][2]
        if free(start, end):
            found.append(NumberSpan(start, end, text[start:end], value, "words", True, "text2num"))
            taken.append((start, end))
        i = j
    return found


def format_localized(value: float, lang: str) -> str:
    """Rendu localisé (Babel) d'une valeur, pour l'affichage uniquement."""
    from babel.numbers import format_decimal

    return format_decimal(value, locale=lang)
