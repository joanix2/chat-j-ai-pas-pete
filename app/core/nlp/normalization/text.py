"""Normalisation textuelle avec table de correspondance vers le texte original.

Chaque caractère de sortie conserve l'intervalle `(début, fin)` du texte original dont il provient : les
positions extraites sur un texte transformé se reportent donc toujours sur l'original.
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass

import regex


@dataclass
class MappedText:
    text: str
    spans: list[tuple[int, int]]

    @classmethod
    def identity(cls, text: str) -> "MappedText":
        return cls(text, [(i, i + 1) for i in range(len(text))])

    def to_original(self, start: int, end: int) -> tuple[int, int]:
        """Intervalle de l'original couvert par `text[start:end]`."""
        if not self.text:
            return (0, 0)
        if end <= start:
            end = start + 1
        start = max(0, min(start, len(self.spans) - 1))
        end = max(start + 1, min(end, len(self.spans)))
        return self.spans[start][0], self.spans[end - 1][1]

    def replace(self, edits: list[tuple[int, int, str]]) -> "MappedText":
        """Remplace des intervalles (coordonnées de ce texte, disjoints) ; les caractères insérés pointent vers
        l'intervalle original remplacé."""
        out: list[str] = []
        spans: list[tuple[int, int]] = []
        pos = 0
        for s, e, new in sorted(edits):
            out.append(self.text[pos:s])
            spans.extend(self.spans[pos:s])
            if new:
                a, b = self.to_original(s, e)
                out.append(new)
                spans.extend([(a, b)] * len(new))
            pos = e
        out.append(self.text[pos:])
        spans.extend(self.spans[pos:])
        return MappedText("".join(out), spans)


_ZERO_WIDTH = {"\u200b", "\u200c", "\u200d", "\ufeff", "\u00ad"}


def _clusters(text: str):
    start = 0
    for i in range(1, len(text) + 1):
        if i == len(text) or not unicodedata.combining(text[i]):
            yield start, i
            start = i


def _map_clusters(m: MappedText, fn) -> MappedText:
    out: list[str] = []
    spans: list[tuple[int, int]] = []
    for s, e in _clusters(m.text):
        new = fn(m.text[s:e])
        if new:
            a, b = m.to_original(s, e)
            out.append(new)
            spans.extend([(a, b)] * len(new))
    return MappedText("".join(out), spans)


def unicode_normalize(original: str) -> MappedText:
    """NFC, formes pleine chasse vers ASCII, suppression des caractères de largeur nulle."""
    def fn(c: str) -> str:
        if c in _ZERO_WIDTH:
            return ""
        c = unicodedata.normalize("NFC", c)
        if len(c) == 1 and "\uff01" <= c <= "\uff5e":
            return chr(ord(c) - 0xFEE0)
        return c
    return _map_clusters(MappedText.identity(original), fn)


_TYPO = {"’": "'", "‘": "'", "ʼ": "'", "′": "'", "“": '"', "”": '"', "„": '"', "‐": "-", "‑": "-", "‒": "-",
         "–": "-", "—": "-", "−": "-", "×": "*", "÷": "/", "…": "...", "·": "*"}


def typographic_normalize(m: MappedText, collapse_spaces: bool = True) -> MappedText:
    """Apostrophes, tirets, guillemets droits, espaces insécables, signes opératoires ; espaces compactés."""
    def fn(c: str) -> str:
        if c in _TYPO:
            return _TYPO[c]
        if unicodedata.category(c[0]) == "Zs" or c in "\t\r\n":
            return " "
        return c
    out = _map_clusters(m, fn)
    if not collapse_spaces:
        return out
    chars: list[str] = []
    spans: list[tuple[int, int]] = []
    for ch, sp in zip(out.text, out.spans):
        if ch == " " and (not chars or chars[-1] == " "):
            continue
        chars.append(ch)
        spans.append(sp)
    while chars and chars[-1] == " ":
        chars.pop()
        spans.pop()
    return MappedText("".join(chars), spans)


# Abréviations sûres (mot entier, insensible à la casse) ; liste volontairement courte.
ABBREVIATIONS: dict[str, dict[str, str]] = {
    "fr": {"qté": "quantité", "qte": "quantité", "cmd": "commande", "cmds": "commandes", "nb": "nombre",
           "nbr": "nombre", "prod": "produit", "dept": "département"},
    "en": {"qty": "quantity", "nb": "number", "prod": "product", "dept": "department"},
}


def expand_abbreviations(m: MappedText, lang: str) -> tuple[MappedText, list[dict]]:
    table = ABBREVIATIONS.get(lang, {})
    edits: list[tuple[int, int, str]] = []
    applied: list[dict] = []
    for w in regex.finditer(r"(?<![\w-])[^\W\d_]+(?![\w-])\.?", m.text):
        word = w.group(0).rstrip(".")
        if word.lower() in table:
            new = table[word.lower()]
            if word[:1].isupper():
                new = new.capitalize()
            end = w.start() + len(word)
            edits.append((w.start(), end, new))
            applied.append({"start": w.start(), "end": end, "from": word, "to": new})
    return (m.replace(edits) if edits else m), applied


def fold(s: str) -> str:
    """Forme de comparaison : minuscules sans accents, apostrophes unifiées (non destructif)."""
    s = unicodedata.normalize("NFD", s.casefold())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return regex.sub(r"[’`]", "'", s)


def singular(word: str) -> str:
    """Singularisation rudimentaire (fr/en) pour la comparaison de termes du schéma."""
    w = fold(word)
    for suf, rep in (("ies", "y"), ("aux", "al"), ("s", ""), ("x", "")):
        if len(w) > 3 and w.endswith(suf):
            return w[: -len(suf)] + rep
    return w
