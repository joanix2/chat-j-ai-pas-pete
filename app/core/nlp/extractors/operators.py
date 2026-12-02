"""Opérateurs (comparaison, arithmétique) et agrégations, par lexique FR/EN ; aucune estimation de confiance."""
from __future__ import annotations

import regex

from ..document import Document, ExtractionContext
from ..models import SymbolCandidate
from .base import BaseExtractor, numbers_of

FLAGS = regex.IGNORECASE | regex.UNICODE


def _w(p: str) -> str:
    return rf"(?<![\w]){p}(?![\w])"


# nom -> (famille, symbole, motifs)
OPERATORS: dict[str, dict[str, tuple[str, str, list[str]]]] = {
    "fr": {
        "GTE": ("comparison", ">=", [_w(r"supérieur(?:e|es|s)?\s+ou\s+égal(?:e|es|s)?\s+(?:à|a)"), _w(r"au\s+moins"),
                                     _w(r"pas\s+moins\s+d(?:e|u|')"), r"≥|>="]),
        "GT": ("comparison", ">", [_w(r"plus\s+d(?:e|u|es)\b"), r"(?<![\w])plus\s+d'", _w(r"plus\s+que"),
                                   _w(r"(?:strictement\s+)?supérieur(?:e|es|s)?\s+(?:à|a)"),
                                   _w(r"dépass(?:e|es|ent|er|ant|ait|aient)"), _w(r"au[- ]dessus\s+d(?:e|u|es)"),
                                   r"(?<![\w])au[- ]dessus\s+d'", _w(r"excède(?:nt)?"),
                                   _w(r"plus\s+(?:grand|élevé|haut|gros)(?:e|es|s)?\s+que"), r"(?<![<>=!-])>(?![=>])"]),
        "LTE": ("comparison", "<=", [_w(r"inférieur(?:e|es|s)?\s+ou\s+égal(?:e|es|s)?\s+(?:à|a)"), _w(r"au\s+plus"),
                                     _w(r"au\s+maximum"), _w(r"pas\s+plus\s+d(?:e|u|')"), r"≤|<="]),
        "LT": ("comparison", "<", [_w(r"moins\s+d(?:e|u|es)\b"), r"(?<![\w])moins\s+d'", _w(r"moins\s+que"),
                                   _w(r"inférieur(?:e|es|s)?\s+(?:à|a)"), _w(r"en[- ]dessous\s+d(?:e|u|es)"),
                                   r"(?<![\w])en[- ]dessous\s+d'", _w(r"sous\s+la\s+barre\s+d(?:e|es|u)"),
                                   r"(?<![<>=!-])<(?![=>])"]),
        "NEQ": ("comparison", "<>", [_w(r"différent(?:e|es|s)?\s+d(?:e|u|es)"), r"(?<![\w])différent(?:e|es|s)?\s+d'",
                                     _w(r"n'est\s+pas\s+égal(?:e)?\s+(?:à|a)"), r"!=|<>|≠"]),
        "EQ": ("comparison", "=", [_w(r"égal(?:e|es|s)?\s+(?:à|a)"), _w(r"exactement"), _w(r"vaut|valent"),
                                   r"(?<![<>=!])==?(?![=>])"]),
        "BETWEEN": ("comparison", "BETWEEN", [_w(r"compris(?:e|es|s)?\s+entre"), _w(r"entre")]),
        "CONTAINS": ("text", "LIKE", [_w(r"contien(?:t|nent)(?:\s+(?:la\s+chaîne|le\s+texte|le\s+mot))?"),
                                      _w(r"contenant"),
                                      _w(r"comport(?:e|ent|ant)(?:\s+(?:la\s+chaîne|le\s+texte|le\s+mot))?"),
                                      _w(r"inclu(?:t|ent|ant)\s+(?:la\s+chaîne|le\s+texte|le\s+mot)"),
                                      # « avec Martin dans leur nom » : l'opérateur porte sur « avec »/« ayant »
                                      # pour que la valeur le suive (contrainte after(op) de la grammaire)
                                      _w(r"(?:avec|ayant)(?=(?:\s+\S+){1,3}\s+dans\s+(?:leur|leurs|son|sa|ses)\s)")]),
        "STARTS_WITH": ("text", "LIKE", [_w(r"commence(?:nt)?\s+par"), _w(r"débute(?:nt)?\s+par")]),
        "ENDS_WITH": ("text", "LIKE", [_w(r"(?:se\s+)?termine(?:nt)?\s+par"), _w(r"finit|finissent\s+par")]),
        "ADD": ("arithmetic", "+", [_w(r"plus"), r"\+", _w(r"ajout(?:é|ée|er)\s+à")]),
        "SUB": ("arithmetic", "-", [_w(r"moins"), r"(?<=\d)\s*-\s*(?=\d)", _w(r"retranch(?:é|ée|er)")]),
        "MUL": ("arithmetic", "*", [_w(r"fois"), _w(r"multipli(?:é|ée|er)\s+par"), r"\*", r"(?<=\d)\s*[x×]\s*(?=\d)"]),
        "DIV": ("arithmetic", "/", [_w(r"divis(?:é|ée|er)\s+par"), r"(?<=\d)\s+/\s+(?=\d)"]),
    },
    "en": {
        "GTE": ("comparison", ">=", [_w(r"at\s+least"), _w(r"(?:greater|more)\s+than\s+or\s+equal\s+to"),
                                     _w(r"no\s+less\s+than"), r"≥|>="]),
        "GT": ("comparison", ">", [_w(r"(?:more|greater|larger|higher|bigger)\s+than"), _w(r"over"), _w(r"above"),
                                   _w(r"exceed(?:s|ed|ing)?"), r"(?<![<>=!-])>(?![=>])"]),
        "LTE": ("comparison", "<=", [_w(r"at\s+most"), _w(r"(?:less|fewer)\s+than\s+or\s+equal\s+to"),
                                     _w(r"no\s+more\s+than"), r"≤|<="]),
        "LT": ("comparison", "<", [_w(r"(?:less|fewer|smaller|lower)\s+than"), _w(r"under"), _w(r"below"),
                                   r"(?<![<>=!-])<(?![=>])"]),
        "NEQ": ("comparison", "<>", [_w(r"different\s+from"), _w(r"not\s+equal\s+to"), r"!=|<>|≠"]),
        "EQ": ("comparison", "=", [_w(r"equal(?:s)?(?:\s+to)?"), _w(r"exactly"), r"(?<![<>=!])==?(?![=>])"]),
        "BETWEEN": ("comparison", "BETWEEN", [_w(r"between")]),
        "CONTAINS": ("text", "LIKE", [_w(r"contains?"), _w(r"containing")]),
        "STARTS_WITH": ("text", "LIKE", [_w(r"starts?\s+with"), _w(r"begins?\s+with")]),
        "ENDS_WITH": ("text", "LIKE", [_w(r"ends?\s+with")]),
        "ADD": ("arithmetic", "+", [_w(r"plus"), r"\+", _w(r"added\s+to")]),
        "SUB": ("arithmetic", "-", [_w(r"minus"), r"(?<=\d)\s*-\s*(?=\d)", _w(r"subtracted\s+from")]),
        "MUL": ("arithmetic", "*", [_w(r"times"), _w(r"multiplied\s+by"), r"\*", r"(?<=\d)\s*[x×]\s*(?=\d)"]),
        "DIV": ("arithmetic", "/", [_w(r"divided\s+by"), r"(?<=\d)\s+/\s+(?=\d)"]),
    },
}

AGGREGATIONS: dict[str, dict[str, list[str]]] = {
    "fr": {
        "AVG": [_w(r"moyenn?e"), _w(r"moyen(?:ne|nes|s)?"), _w(r"en\s+moyenne")],
        "SUM": [_w(r"somme"), _w(r"total(?:e|es|aux)?"), _w(r"au\s+total"), _w(r"cumul(?:é|ée|és|ées)?")],
        "COUNT": [_w(r"combien(?:\s+d(?:e|'|es))?"), r"(?<![\w])nombre\s+(?:total\s+)?d(?:e|'|es)", _w(r"nombre"),
                  _w(r"compte(?:r)?"), _w(r"comptage"), _w(r"dénombr\w+")],
        "MAX": [_w(r"maximum"), _w(r"maximal(?:e|es|aux)?"), _w(r"max"),
                _w(r"plus\s+(?:grand|élevé|haut|gros|cher|important)(?:e|es|s)?")],
        "MIN": [_w(r"minimum"), _w(r"minimal(?:e|es|aux)?"), _w(r"min"),
                _w(r"plus\s+(?:petit|bas|faible)(?:e|es|s)?"), _w(r"moins\s+cher(?:s)?")],
    },
    "en": {
        "AVG": [_w(r"average"), _w(r"mean"), _w(r"avg"), _w(r"on\s+average")],
        "SUM": [_w(r"sum"), _w(r"total"), _w(r"overall"), _w(r"cumulative")],
        "COUNT": [_w(r"how\s+many"), _w(r"count"), _w(r"number\s+of")],
        "MAX": [_w(r"maximum"), _w(r"max"), _w(r"highest"), _w(r"largest"), _w(r"biggest"), _w(r"greatest"),
                _w(r"most\s+expensive")],
        "MIN": [_w(r"minimum"), _w(r"min"), _w(r"lowest"), _w(r"smallest"), _w(r"cheapest"),
                _w(r"least\s+expensive")],
    },
}


class OperatorExtractor(BaseExtractor):
    name = "OperatorExtractor"
    produces = ("OPERATOR",)
    description = "Opérateurs de comparaison, de texte et arithmétiques (lexique FR/EN)."

    def extract(self, document: Document, context: ExtractionContext) -> list[SymbolCandidate]:
        text = document.text
        table = OPERATORS.get(context.language, OPERATORS["fr"])
        raw: list[tuple[int, int, str]] = []
        for name, (_fam, _sym, patterns) in table.items():
            for p in patterns:
                for m in regex.finditer(p, text, FLAGS):
                    if m.end() > m.start():
                        raw.append((m.start(), m.end(), name))
        # À longueur décroissante : « plus de » l'emporte sur « plus » ; les chevauchements entre familles différentes
        # (comparaison / arithmétique) ne sont pas conservés pour une même portion de texte.
        raw.sort(key=lambda r: (-(r[1] - r[0]), r[0]))
        kept: list[tuple[int, int, str]] = []
        for s, e, n in raw:
            if all(e <= s2 or s >= e2 for s2, e2, _ in kept):
                kept.append((s, e, n))
        nums = numbers_of(document, context)
        out = []
        for s, e, n in sorted(kept):
            fam, sym, _ = table[n]
            between_numbers = any(x.end <= s and not text[x.end:s].strip(" ") for x in nums) and \
                any(x.start >= e and not text[e:x.start].strip(" ") for x in nums)
            if fam == "arithmetic":
                status = "certain" if between_numbers or text[s:e].strip() in tuple("+-*/x×") else "hypothesis"
            elif n == "BETWEEN":
                status = "certain" if regex.search(r"(?<![\w])(?:et|and)(?![\w])", text[e:], FLAGS) else "hypothesis"
            else:
                status = "certain"
            if n == "SUB" and regex.search(r"\d{4}-\d{1,2}(?:-\d{1,2})?", text[max(0, s - 4): e + 3]):
                continue  # tiret d'une date ISO
            out.append(document.candidate(
                type="OPERATOR", start=s, end=e, source="lexicon", extractor=self.name, status=status,
                normalized_value={"name": n, "symbol": sym, "family": fam, "arity": 3 if n == "BETWEEN" else 2},
                metadata={"phrase": text[s:e]}))
        return out


class AggregationExtractor(BaseExtractor):
    name = "AggregationExtractor"
    produces = ("AGGREGATION",)
    description = "Agrégations (moyenne, somme, comptage, maximum, minimum) par lexique FR/EN."

    def extract(self, document: Document, context: ExtractionContext) -> list[SymbolCandidate]:
        text = document.text
        table = AGGREGATIONS.get(context.language, AGGREGATIONS["fr"])
        raw: list[tuple[int, int, str]] = []
        for name, patterns in table.items():
            for p in patterns:
                for m in regex.finditer(p, text, FLAGS):
                    raw.append((m.start(), m.end(), name))
        raw.sort(key=lambda r: (-(r[1] - r[0]), r[0]))
        kept: list[tuple[int, int, str]] = []
        for s, e, n in raw:
            if all(e <= s2 or s >= e2 for s2, e2, _ in kept):
                kept.append((s, e, n))
        return [document.candidate(type="AGGREGATION", start=s, end=e, normalized_value={"name": n, "sql": n},
                                   source="lexicon", extractor=self.name, metadata={"phrase": text[s:e]})
                for s, e, n in sorted(kept)]


def lexicon_spans(text: str, language: str) -> list[tuple[int, int]]:
    """Positions des termes du lexique (opérateurs et agrégations, sauf symboles) dans `text`."""
    out = []
    for table in (OPERATORS.get(language, OPERATORS["fr"]), ):
        for _name, (_fam, _sym, patterns) in table.items():
            for p in patterns:
                out += [(m.start(), m.end()) for m in regex.finditer(p, text, FLAGS)
                        if m.end() > m.start() and any(ch.isalpha() for ch in m.group())]
    for patterns in AGGREGATIONS.get(language, AGGREGATIONS["fr"]).values():
        for p in patterns:
            out += [(m.start(), m.end()) for m in regex.finditer(p, text, FLAGS) if m.end() > m.start()]
    return sorted(set(out))
