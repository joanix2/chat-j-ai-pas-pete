"""Correction orthographique réversible : hypothèses, jamais de remplacement silencieux.

Sources, par priorité : (1) vocabulaire du schéma et des valeurs connues (RapidFuzz, distance de
Damerau-Levenshtein), (2) dictionnaire de fréquences général (SymSpellPy). Chaque correction est une
hypothèse (`Correction`) avec son original, ses alternatives et sa distance ; seules celles dont la source
figure dans `apply` (ou acceptées explicitement) modifient le texte de travail. Le texte original n'est jamais
modifié et toutes les positions restent exprimées sur celui-ci.
"""
from __future__ import annotations

from functools import lru_cache
from importlib import resources
from pathlib import Path

from rapidfuzz import process
from rapidfuzz.distance import DamerauLevenshtein
from symspellpy import SymSpell, Verbosity

from .document import WTok
from .models import Correction, ProtectedSpan
from .normalization.text import MappedText, fold

DATA = Path(__file__).parent / "data"
NEVER_CORRECT = {"quoted", "identifier", "email", "url", "number", "lexicon"}
REAL_WORD_COUNT = 100_000  # un mot attesté au-delà de ce seuil n'est jamais « corrigé » vers le vocabulaire métier


@lru_cache(maxsize=4)
def symspell(lang: str) -> SymSpell | None:
    path = DATA / "fr_freq.txt" if lang == "fr" else Path(str(resources.files("symspellpy") / "frequency_dictionary_en_82_765.txt"))
    if not path.exists():
        return None
    sym = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
    sym.load_dictionary(str(path), term_index=0, count_index=1, separator=" ", encoding="utf-8")
    # la liste de fréquences omet certaines formes très courantes (« était ») : les mots-outils spaCy sont ajoutés
    stop = __import__(f"spacy.lang.{lang}.stop_words", fromlist=["STOP_WORDS"]).STOP_WORDS
    for w in stop:
        if w.isalpha() and w not in sym.words:
            sym.create_dictionary_entry(w, 10**8)
    return sym


def _adapt_case(typed: str, suggestion: str, keep_display: bool) -> str:
    if typed.isupper() and len(typed) > 1:
        return suggestion.upper()
    if typed[:1].isupper():
        return suggestion[:1].upper() + suggestion[1:]
    return suggestion if keep_display else suggestion.lower()


def _max_distance(word: str) -> int:
    return 0 if len(word) < 4 else 1 if len(word) <= 5 else 2


class SpellCorrector:
    def __init__(self, lang: str, vocabulary: dict[str, tuple[str, str]] | None = None, use_symspell: bool = True,
                 apply: tuple[str, ...] = ("schema", "values", "symspell")) -> None:
        self.lang = lang
        self.vocab = vocabulary or {}
        self.sym = symspell(lang) if use_symspell else None
        self.apply = apply
        self._keys = list(self.vocab)

    def _count(self, word: str) -> int:
        return self.sym.words.get(word, 0) if self.sym else 0

    def propose(self, norm: MappedText, tokens: list[WTok], protected: list[ProtectedSpan],
                decisions: dict[str, str] | None = None) -> list[tuple[Correction, tuple[int, int]]]:
        """Corrections proposées avec leur intervalle dans le texte normalisé ; `decisions` : id -> accept|reject|texte."""
        decisions = decisions or {}
        out: list[tuple[Correction, tuple[int, int]]] = []
        for k, tok in enumerate(tokens):
            word = tok.text
            if tok.is_punct or tok.is_space or len(word) < 4 or not word.isalpha() or tok.like_num:
                continue
            if any(p.kind in NEVER_CORRECT and p.start <= norm.to_original(tok.start, tok.end)[0] < p.end for p in protected):
                continue
            proper = word[:1].isupper() and not word.isupper() and k > 0 and not _after_sentence_end(tokens, k)
            best = self._domain(word, proper) or (None if proper else self._general(word))
            if best is None:
                continue
            suggestion, alternatives, source, method, dist, sim = best
            a, b = norm.to_original(tok.start, tok.end)
            cid = f"corr:{a}-{b}"
            corr = Correction(id=cid, start=a, end=b, original=word, suggestion=suggestion, alternatives=alternatives,
                              source=source, method=method, distance=dist, similarity=sim)
            decision = decisions.get(cid)
            if decision == "accept":
                corr.status, corr.applied = "accepted", True
            elif decision == "reject":
                corr.status, corr.applied = "rejected", False
            elif decision:
                corr.status, corr.suggestion, corr.applied = "custom", decision, True
            else:
                corr.applied = source in self.apply
            out.append((corr, (tok.start, tok.end)))
        return out

    def _domain(self, word: str, proper: bool):
        f = fold(word)
        if f in self.vocab or not self._keys:
            return None
        if self._count(word.lower()) >= REAL_WORD_COUNT:
            return None
        d = _max_distance(f)
        if d == 0:
            return None
        hits = process.extract(f, self._keys, scorer=DamerauLevenshtein.distance, score_cutoff=d, limit=4)
        if proper:
            hits = [h for h in hits if self.vocab[h[0]][1] == "values"]
        if not hits:
            return None
        key, dist, _ = hits[0]
        shown, source = self.vocab[key]
        alts = [self.vocab[h[0]][0] for h in hits[1:] if h[1] == dist]
        return (_adapt_case(word, shown, source == "values"), alts, source, "rapidfuzz", int(dist),
                round(DamerauLevenshtein.normalized_similarity(f, key), 4))

    def _general(self, word: str):
        if self.sym is None or "-" in word or word.isupper():
            return None
        low = word.lower()
        if low in self.sym.words or any(low[: -len(suf)] in self.sym.words for suf in ("s", "x", "es") if low.endswith(suf)):
            return None
        d = 1 if len(low) < 8 else 2
        found = self.sym.lookup(low, Verbosity.CLOSEST, max_edit_distance=d)
        if not found:
            return None
        found = sorted(found, key=lambda s: (s.distance, -s.count))
        top = found[0]
        if top.term == low:
            return None
        return (_adapt_case(word, top.term, False), [s.term for s in found[1:4]], "symspell", "symspell",
                int(top.distance), None)


def _after_sentence_end(tokens: list[WTok], k: int) -> bool:
    j = k - 1
    while j >= 0 and tokens[j].is_space:
        j -= 1
    return j < 0 or tokens[j].text in {".", "!", "?", ":"}
