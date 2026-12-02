"""Extracteurs textuels : booléens, textes entre guillemets/identifiants, entités nommées."""
from __future__ import annotations

import regex

from ..document import Document, ExtractionContext
from ..models import SymbolCandidate
from .base import BaseExtractor

_BOOL = {
    "fr": {"vrai": True, "faux": False, "oui": True, "non": False},
    "en": {"true": True, "false": False, "yes": True, "no": False},
}
_COMMON = {"oui", "non", "yes", "no"}  # mots courants : seulement des hypothèses
# étiquettes spaCy traitées par des extracteurs dédiés
_NUMERIC_LABELS = {"DATE", "TIME", "CARDINAL", "ORDINAL", "MONEY", "PERCENT", "QUANTITY"}


class BooleanExtractor(BaseExtractor):
    name = "BooleanExtractor"
    produces = ("BOOLEAN",)
    description = "Valeurs booléennes (vrai/faux, oui/non, true/false, yes/no)."

    def extract(self, document: Document, context: ExtractionContext) -> list[SymbolCandidate]:
        table = _BOOL.get(context.language, _BOOL["fr"])
        out = []
        for m in regex.finditer(r"(?<![\w])(" + "|".join(table) + r")(?![\w])", document.text, regex.IGNORECASE):
            word = m.group(1).lower()
            out.append(document.candidate(
                type="BOOLEAN", start=m.start(), end=m.end(), normalized_value=table[word], source="lexicon",
                extractor=self.name, status="hypothesis" if word in _COMMON else "certain"))
        return out


class TextExtractor(BaseExtractor):
    name = "TextExtractor"
    produces = ("TEXT",)
    description = "Textes entre guillemets, identifiants (SKU-123), e-mails et URL : valeurs littérales intactes."

    def extract(self, document: Document, context: ExtractionContext) -> list[SymbolCandidate]:
        out = []
        for p in document.protected:
            if p.kind not in ("quoted", "identifier", "email", "url"):
                continue
            # `p` est exprimé en coordonnées du texte normalisé ; on retrouve le même intervalle dans le texte de travail
            s, e = _locate(document, p.start, p.end)
            if s is None:
                continue
            value = document.text[s:e]
            if p.kind == "quoted":
                value = value[1:-1].strip() if len(value) >= 2 else value
            out.append(document.candidate(type="TEXT", start=s, end=e, normalized_value=value, source="regex",
                                          extractor=self.name, metadata={"kind": p.kind}))
        return out


def _locate(document: Document, o_start: int, o_end: int) -> tuple[int | None, int | None]:
    """Intervalle du texte de travail dont l'original couvre exactement [o_start, o_end)."""
    w = document.working
    assert w is not None
    idx = [i for i, (a, b) in enumerate(w.spans) if a >= o_start and b <= o_end]
    return (idx[0], idx[-1] + 1) if idx else (None, None)


class NamedEntityExtractor(BaseExtractor):
    name = "NamedEntityExtractor"
    produces = ("ENTITY",)
    description = "Entités nommées (spaCy) et valeurs connues du schéma ou de la base (gazetteer)."

    def extract(self, document: Document, context: ExtractionContext) -> list[SymbolCandidate]:
        out: list[SymbolCandidate] = []
        taken: list[tuple[int, int]] = []
        if context.linker is not None:
            for l in context.linker.find_values(document.wtokens):
                s, e = l.start, l.end
                taken.append((s, e))
                out.append(document.candidate(
                    type="ENTITY", start=s, end=e, normalized_value=l.metadata.get("value"),
                    source="gazetteer" if l.method == "exact" else "rapidfuzz", extractor=self.name,
                    confidence=l.similarity, status="certain" if l.method == "exact" else "hypothesis",
                    suffix=f"@{l.target}",
                    metadata={"label": "VALUE", "attribute": l.target, "table": l.metadata.get("table"),
                              "method": l.method}))
        if document.spacy is not None:
            for ent in document.spacy.ents:
                if ent.label_ in _NUMERIC_LABELS:
                    continue
                if any(not (ent.end_char <= a or ent.start_char >= b) for a, b in taken):
                    continue  # déjà couvert par une valeur connue (gazetteer)
                if _false_entity(ent, context.language):
                    continue
                out.append(document.candidate(
                    type="ENTITY", start=ent.start_char, end=ent.end_char, normalized_value=ent.text,
                    source="spacy", extractor=self.name, metadata={"label": ent.label_}))
        return out


def _false_entity(ent, lang: str) -> bool:
    """Faux positifs fréquents du petit modèle : mots-outils, impératifs ou interrogatifs en début de phrase."""
    from ..correction import REAL_WORD_COUNT, symspell

    if all(t.is_stop for t in ent):
        return True
    if not any(t.pos_ == "PROPN" for t in ent) and (ent.label_ == "MISC" or all(
            t.is_stop or t.pos_ in ("VERB", "AUX", "ADV", "DET", "PRON") for t in ent)):
        return True
    sym = symspell(lang)
    # « dans la ville de Paris » : le petit modèle étiquette parfois « ville de » ; une suite de mots courants
    # entièrement en minuscules n'est pas un nom propre
    if sym and not any(c.isupper() for c in ent.text) and all(t.is_stop or sym.words.get(t.lower_, 0) > 0 for t in ent):
        return True
    first = ent[0]
    sentence_start = first.i == 0 or first.nbor(-1).text in {".", "!", "?", ":"}
    return bool(len(ent) == 1 and sentence_start and sym and sym.words.get(first.text.lower(), 0) >= REAL_WORD_COUNT)
