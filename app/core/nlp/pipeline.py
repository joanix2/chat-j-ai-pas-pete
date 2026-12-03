"""Pipeline NLP local et modulaire en 15 étapes ; aucune génération par modèle de langage.

Chaque étape produit une sortie inspectable (`StepTrace`) et peut être désactivée par configuration. Les
positions publiques (jetons, entités, candidats, corrections, liens) sont toujours exprimées sur le texte
original, quelle que soit la transformation intermédiaire (normalisation, correction orthographique).
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from typing import Any, Callable

import regex

from ...schema.model import Schema
from .correction import SpellCorrector
from .document import Document, ExtractionContext, WTok
from .models import (DEFAULT_CANONICAL_UNITS, DEFAULT_REFERENCE_DATE, STEP_NAMES, Analysis, Entity, NLPConfig,
                     ProtectedSpan, StepTrace, SymbolCandidate, Token)
from .normalization.dates import localize
from .normalization.text import (MappedText, expand_abbreviations, typographic_normalize, unicode_normalize)
from .registry import ExtractorRegistry, default_extractor_registry
from .schema_linking import SchemaLinker

SPACY_MODELS = {"fr": "fr_core_news_sm", "en": "en_core_web_sm"}
SUPPORTED = tuple(SPACY_MODELS)
_LOCK = threading.RLock()


_LINKERS: dict[tuple[int, int, bool], tuple[Any, Any, SchemaLinker]] = {}
_LINKERS_LOCK = threading.Lock()


def _shared_linker(schema: Schema, values: Any, use_descriptions: bool) -> SchemaLinker:
    """Un lieur par (schéma, valeurs) : son index des valeurs (des milliers d'entrées sur une vraie base) n'est
    construit qu'une fois. Clé par identité des objets, conservés pour qu'un identifiant ne soit pas réutilisé ;
    un schéma modifié est un nouvel objet."""
    key = (id(schema), id(values), use_descriptions)
    with _LINKERS_LOCK:
        hit = _LINKERS.get(key)
        if hit is not None and hit[0] is schema and hit[1] is values:
            return hit[2]
        linker = SchemaLinker(schema, values, use_descriptions=use_descriptions)
        if len(_LINKERS) >= 16:
            _LINKERS.pop(next(iter(_LINKERS)))
        _LINKERS[key] = (schema, values, linker)
        return linker


@lru_cache(maxsize=4)
def load_spacy(lang: str):
    """Charge le modèle spaCy ; sans modèle installé, repli sur un tokeniseur vide (None signale l'absence)."""
    import spacy

    try:
        return spacy.load(SPACY_MODELS[lang])
    except OSError:
        return None


def blank_spacy(lang: str):
    import spacy

    return spacy.blank(lang)


# -- priorité des types pour la résolution d'ambiguïtés (règles explicites, pas des probabilités) --------------------
TYPE_PRIORITY = {"MONEY": 90, "PERCENT": 85, "QUANTITY": 80, "DURATION": 75, "DATE_RANGE": 72, "DATE": 70, "TIME": 65,
                 "OPERATOR": 60, "AGGREGATION": 60, "CONCEPT": 58, "RELATIONSHIP": 57, "TABLE": 56, "ATTRIBUTE": 55, "DECIMAL": 50,
                 "INTEGER": 45, "BOOLEAN": 40, "TEXT": 35, "ENTITY": 30}
_STATUS_ORDER = {"certain": 0, "manual": 0, "hypothesis": 1}

_FR_MARK = {"affiche", "affichez", "montre", "montrez", "liste", "combien", "quel", "quels", "quelle", "quelles",
            "clients", "commandes", "produits", "depuis", "moyen", "moyenne", "habitent", "les", "des", "est", "sont"}
_EN_MARK = {"show", "list", "how", "many", "what", "which", "customers", "orders", "products", "since", "average",
            "the", "of", "are", "with", "than"}


def detect_language(text: str) -> dict[str, Any]:
    from spacy.lang.en.stop_words import STOP_WORDS as EN
    from spacy.lang.fr.stop_words import STOP_WORDS as FR

    words = regex.findall(r"[^\W\d_]+", text.lower())
    fr = sum(w in (FR - EN) or w in _FR_MARK - _EN_MARK for w in words) + 0.5 * sum(c in "éèêàçùôîâœ" for c in text.lower())
    en = sum(w in (EN - FR) or w in _EN_MARK - _FR_MARK for w in words)
    if fr == en:
        return {"detected": "fr", "scores": {"fr": fr, "en": en}, "ambiguous": True, "method": "stopwords"}
    return {"detected": "fr" if fr > en else "en", "scores": {"fr": fr, "en": en}, "ambiguous": False,
            "method": "stopwords"}


_PROTECTED = (
    ("quoted", regex.compile(r'"[^"\n]+"|«[^»\n]+»|(?<![\w])\'[^\'\n]{1,80}\'(?![\w])')),
    ("email", regex.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("url", regex.compile(r"(?:https?://|www\.)\S+")),
    ("identifier", regex.compile(r"(?<![\w-])(?:[A-Z]{2,}[-_]?\d[\w-]*|[A-Za-z]+[-_]\d[\w-]*)(?![\w-])")),
)


@dataclass
class _State:
    document: Document
    config: NLPConfig
    registry: ExtractorRegistry
    schema: Schema | None
    values: dict[str, list[Any]]
    context: ExtractionContext | None = None
    linker: SchemaLinker | None = None
    warnings: list[str] = field(default_factory=list)
    detected: dict[str, Any] = field(default_factory=dict)
    spacy_doc: Any = None
    unrecognized: list[dict[str, Any]] = field(default_factory=list)
    symbolic: dict[str, Any] = field(default_factory=dict)


class NLPPipeline:
    def __init__(self, registry: ExtractorRegistry | None = None) -> None:
        self.registry = registry or default_extractor_registry()

    # ------------------------------------------------------------------------------------------------------
    def analyze(self, text: str, config: NLPConfig | None = None, schema: Schema | None = None,
                values: dict[str, list[Any]] | None = None) -> Analysis:
        config = config or NLPConfig()
        st = _State(Document(original=text), config, self.registry, schema, values or {})
        steps: list[tuple[str, Callable[[_State], dict[str, Any]]]] = [
            ("language_detection", self._language), ("unicode_normalization", self._unicode),
            ("typographic_normalization", self._typographic), ("tokenization", self._tokenize),
            ("protected_segments", self._protect), ("spelling_correction", self._correct),
            ("lemmatization", lambda s_: self._view(s_, "lemmatization")),
            ("morphosyntax", lambda s_: self._view(s_, "morphosyntax")),
            ("dependencies", lambda s_: self._view(s_, "dependencies")),
            ("named_entities", lambda s_: self._view(s_, "named_entities")), ("value_extraction", self._extract_values),
            ("value_normalization", self._normalize_values), ("concept_identification", self._concepts),
            ("ambiguity_resolution", self._ambiguities), ("symbolic_context", self._symbolic)]
        assert tuple(n for n, _ in steps) == STEP_NAMES
        trace: list[StepTrace] = []
        for name, fn in steps:
            t0 = time.perf_counter()
            st.warnings = []
            out: dict[str, Any] = {}
            err = None
            enabled = config.enabled(name)
            if enabled:
                try:
                    out = fn(st) or {}
                except Exception as exc:  # une étape en échec n'interrompt pas l'analyse
                    err = f"{type(exc).__name__}: {exc}"
            if not enabled:
                self._fallback(name, st)
                out = {}
            trace.append(StepTrace(name=name, enabled=enabled, duration_ms=round((time.perf_counter() - t0) * 1000, 3),
                                   output=out if enabled else {}, warnings=list(st.warnings), error=err))
        return self._result(st, trace)

    # -- étapes ---------------------------------------------------------------------------------------------
    def _lang(self, st: _State) -> str:
        return st.document.language

    def _language(self, st: _State) -> dict[str, Any]:
        st.detected = detect_language(st.document.original)
        wanted = st.config.language
        if wanted in SUPPORTED:
            st.document.language = wanted
        else:
            if wanted != "auto":
                st.warnings.append(f"langue « {wanted} » non prise en charge : détection automatique")
            st.document.language = st.detected["detected"]
        if st.detected["ambiguous"]:
            st.warnings.append("détection ambiguë : français par défaut")
        return {**st.detected, "used": st.document.language}

    def _unicode(self, st: _State) -> dict[str, Any]:
        st.document.norm = unicode_normalize(st.document.original)
        return {"text": st.document.norm.text, "changed": st.document.norm.text != st.document.original}

    def _typographic(self, st: _State) -> dict[str, Any]:
        d = st.document
        d.norm = typographic_normalize(d.norm or MappedText.identity(d.original))
        applied: list[dict] = []
        if st.config.step("typographic_normalization").params.get("expand_abbreviations", True):
            d.norm, applied = expand_abbreviations(d.norm, d.language)
        return {"text": d.norm.text, "abbreviations": applied}

    def _nlp(self, st: _State):
        lang = st.document.language
        nlp = load_spacy(lang)
        if nlp is None:
            st.warnings.append(f"modèle spaCy {SPACY_MODELS[lang]} non installé : tokeniseur seul")
            return blank_spacy(lang), False
        return nlp, True

    def _tokenize(self, st: _State) -> dict[str, Any]:
        d = st.document
        nlp, _full = self._nlp(st)
        doc = nlp.make_doc(d.norm.text)  # type: ignore[union-attr]
        d.prelim_tokens = [_wtok(t) for t in doc]
        return {"tokens": [t.text for t in d.prelim_tokens if not t.is_space], "tokenizer": f"spacy:{nlp.meta.get('name', 'blank')}"}

    def _protect(self, st: _State) -> dict[str, Any]:
        d = st.document
        norm = d.norm
        taken: list[tuple[int, int]] = []
        found: list[ProtectedSpan] = []
        for kind, pat in _PROTECTED:
            for m in pat.finditer(norm.text):
                if any(not (m.end() <= a or m.start() >= b) for a, b in taken):
                    continue
                taken.append((m.start(), m.end()))
                a, b = norm.to_original(m.start(), m.end())
                found.append(ProtectedSpan(start=a, end=b, kind=kind, text=d.original[a:b]))
        # termes du lexique des opérateurs et agrégations (« contient », « dépasse », « moyenne ») : jamais corrigés
        # vers le vocabulaire métier
        from .extractors.operators import lexicon_spans
        for s_, e_ in lexicon_spans(norm.text, self._lang(st)):
            if any(not (e_ <= a or s_ >= b) for a, b in taken):
                continue
            taken.append((s_, e_))
            a, b = norm.to_original(s_, e_)
            found.append(ProtectedSpan(start=a, end=b, kind="lexicon", text=d.original[a:b]))
        d.protected = sorted(found, key=lambda p: p.start)
        return {"segments": [p.model_dump() for p in d.protected]}

    def _linker(self, st: _State) -> SchemaLinker | None:
        if st.linker is None and st.schema is not None:
            params = st.config.step("concept_identification").params
            st.linker = _shared_linker(st.schema, st.values, bool(params.get("use_descriptions", False)))
        return st.linker

    def _correct(self, st: _State) -> dict[str, Any]:
        d = st.document
        p = st.config.step("spelling_correction").params
        linker = self._linker(st)
        corrector = SpellCorrector(d.language, linker.vocabulary() if linker else {}, p.get("symspell", True),
                                   tuple(p.get("apply", ("schema", "values", "symspell"))))
        proposals = corrector.propose(d.norm, d.prelim_tokens, d.protected, st.config.corrections)  # type: ignore[arg-type]
        d.corrections = [c for c, _ in proposals]
        edits = [(s, e, c.suggestion) for c, (s, e) in proposals if c.applied]
        d.working = d.norm.replace(edits) if edits else d.norm  # type: ignore[union-attr]
        return {"corrections": [c.model_dump() for c in d.corrections], "working": d.working.text}

    def _ensure_spacy(self, st: _State) -> None:
        """Analyse spaCy en une seule passe ; lemmes, morphosyntaxe, dépendances et entités n'en sont que des vues."""
        if st.spacy_doc is not None:
            return
        d = st.document
        if d.working is None:
            d.working = d.norm or MappedText.identity(d.original)
        needed: set[str] = {"tok2vec"}
        cfg = st.config
        if cfg.enabled("lemmatization"):
            needed |= {"tagger", "morphologizer", "attribute_ruler", "lemmatizer"}
        if cfg.enabled("morphosyntax"):
            needed |= {"tagger", "morphologizer", "attribute_ruler"}
        if cfg.enabled("dependencies"):
            needed |= {"parser", "tagger", "morphologizer"}
        if cfg.enabled("named_entities"):
            needed |= {"ner"}
        nlp, full = self._nlp(st)
        if full:
            with _LOCK:
                with nlp.select_pipes(enable=[n for n in nlp.pipe_names if n in needed]):
                    doc = nlp(d.working.text)
        else:
            doc = nlp.make_doc(d.working.text)
        st.spacy_doc = doc
        d.spacy = doc
        self._materialize(st)

    def _view(self, st: _State, name: str) -> dict[str, Any]:
        self._ensure_spacy(st)
        return self._step_view(st, name)

    def _materialize(self, st: _State) -> None:
        d, cfg, doc = st.document, st.config, st.spacy_doc
        w = d.working
        d.wtokens = [_wtok(t, lemma=cfg.enabled("lemmatization"), pos=cfg.enabled("morphosyntax")) for t in doc]
        pos_on, morph_on, dep_on = cfg.enabled("morphosyntax"), cfg.enabled("morphosyntax"), cfg.enabled("dependencies")
        lem_on = cfg.enabled("lemmatization")
        tokens: list[Token] = []
        for t in doc:
            if t.is_space:
                continue
            a, b = w.to_original(t.idx, t.idx + len(t.text))  # type: ignore[union-attr]
            prot = next((p.kind for p in d.protected if p.start <= a < p.end), None)
            tokens.append(Token(
                i=t.i, text=t.text, start=a, end=b, lemma=t.lemma_ if lem_on and t.lemma_ else None,
                pos=t.pos_ or None if pos_on else None, tag=t.tag_ or None if pos_on else None,
                morph=str(t.morph) or None if morph_on else None, dep=t.dep_ or None if dep_on else None,
                head=t.head.i if dep_on and doc.has_annotation("DEP") else None, is_stop=t.is_stop, protected=prot))
        d.tokens = tokens
        d.entities = []
        if cfg.enabled("named_entities"):
            for e in doc.ents:
                a, b = w.to_original(e.start_char, e.end_char)  # type: ignore[union-attr]
                d.entities.append(Entity(text=e.text, label=e.label_, start=a, end=b))

    def _step_view(self, st: _State, name: str) -> dict[str, Any]:
        d = st.document
        if name == "lemmatization":
            return {"lemmas": [{"text": t.text, "lemma": t.lemma} for t in d.tokens]}
        if name == "morphosyntax":
            return {"tokens": [{"text": t.text, "pos": t.pos, "tag": t.tag, "morph": t.morph} for t in d.tokens]}
        if name == "dependencies":
            return {"arcs": [{"i": t.i, "text": t.text, "dep": t.dep, "head": t.head} for t in d.tokens]}
        if name == "named_entities":
            return {"entities": [e.model_dump() for e in d.entities]}
        return {}

    def _extract_values(self, st: _State) -> dict[str, Any]:
        self._ensure_spacy(st)
        ctx = self._context(st)
        st.document.candidates = []
        counts: dict[str, int] = {}
        for ex in self.registry.stage("value", st.config.extractors):
            try:
                found = ex.extract(st.document, ctx)
            except Exception as exc:
                st.warnings.append(f"{ex.name} : {type(exc).__name__}: {exc}")
                continue
            counts[ex.name] = len(found)
            st.document.candidates.extend(found)
        return {"counts": counts, "candidates": [c.id for c in st.document.candidates]}

    def _context(self, st: _State) -> ExtractionContext:
        if st.context is None:
            ref = st.config.reference_date or DEFAULT_REFERENCE_DATE
            st.context = ExtractionContext(
                config=st.config, language=st.document.language, reference=localize(ref, st.config.timezone),
                timezone=st.config.timezone, schema=st.schema, linker=self._linker(st), values=st.values,
                canonical_units={**DEFAULT_CANONICAL_UNITS, **st.config.canonical_units})
        return st.context

    def _normalize_values(self, st: _State) -> dict[str, Any]:
        from babel.dates import format_date
        from babel.numbers import format_currency, format_decimal, format_percent

        from .normalization.units import normalize_quantity

        ctx, lang = self._context(st), st.document.language
        changed = 0
        for c in st.document.candidates:
            v, md = c.normalized_value, c.metadata
            try:
                if c.type == "QUANTITY" and "original" not in v:
                    c.normalized_value = normalize_quantity(v["value"], v["unit"], ctx.canonical_units)
                    md["display"] = f"{format_decimal(c.normalized_value['value'], locale=lang)} {c.normalized_value['symbol']}"
                    changed += 1
                elif c.type in ("INTEGER", "DECIMAL"):
                    md["display"] = format_decimal(v, locale=lang)
                elif c.type == "MONEY":
                    md["display"] = format_currency(v["amount"], v["currency"], locale=lang)
                elif c.type == "PERCENT":
                    md["display"] = format_percent(v["ratio"], locale=lang)
                elif c.type == "DATE" and isinstance(v, str) and len(v) == 10:
                    md["display"] = format_date(datetime.fromisoformat(v).date(), format="long", locale=lang)
                elif c.type == "DATE_RANGE":
                    md["display"] = f"{v['start']} → {v['end']}" if v.get("start") and v.get("end") else str(v)
            except Exception as exc:  # affichage seulement : ne doit jamais invalider un candidat
                st.warnings.append(f"{c.id} : affichage impossible ({exc})")
        return {"converted_quantities": changed, "canonical_units": ctx.canonical_units}

    def _concepts(self, st: _State) -> dict[str, Any]:
        d = st.document
        ctx = self._context(st)
        linker = self._linker(st)
        d.schema_links = linker.link(d.wtokens) if linker else []
        if linker is None:
            st.warnings.append("aucun schéma fourni : pas de liaison au schéma")
        concept = []
        for ex in self.registry.stage("concept", st.config.extractors):
            try:
                concept.extend(ex.extract(d, ctx))
            except Exception as exc:
                st.warnings.append(f"{ex.name} : {type(exc).__name__}: {exc}")
        d.candidates.extend(concept)
        self._apply_edits(st)
        return {"links": [l.model_dump() for l in d.schema_links], "candidates": [c.id for c in concept]}

    def _apply_edits(self, st: _State) -> None:
        edits = st.config.edits
        d = st.document
        d.candidates = [c for c in d.candidates if c.id not in set(edits.removed)]
        for c in d.candidates:
            patch = edits.modified.get(c.id)
            if patch:
                for k, v in patch.items():
                    if k in ("normalized_value", "type", "status", "metadata", "raw_text"):
                        setattr(c, k, {**c.metadata, **v} if k == "metadata" else v)
                if c.status != "manual":
                    c.status = "manual"
        d.candidates.extend(a.model_copy(update={"status": "manual"}) for a in edits.added)
        seen: set[str] = set()
        unique = []
        for c in d.candidates:
            if c.id not in seen:
                seen.add(c.id)
                unique.append(c)
        d.candidates = unique

    def _ambiguities(self, st: _State) -> dict[str, Any]:
        d = st.document
        d.candidates = split_aggregation_edges(d.candidates)
        groups = resolve_ambiguities(d.candidates)
        st.unrecognized = self._find_unrecognized(st)
        return {"groups": groups, "unrecognized": st.unrecognized}

    def _find_unrecognized(self, st: _State) -> list[dict[str, Any]]:
        d = st.document
        spans = [(c.start, c.end) for c in d.candidates] + [(p.start, p.end) for p in d.protected]
        out = []
        for t in d.tokens:
            if t.is_stop or not t.text.isalpha() or len(t.text) < 3:
                continue
            if t.pos is not None and t.pos not in ("NOUN", "PROPN", "ADJ", "VERB", "NUM", "X"):
                continue
            if any(a <= t.start and t.end <= b for a, b in spans):
                continue
            out.append({"text": t.text, "start": t.start, "end": t.end, "pos": t.pos, "lemma": t.lemma})
        return out

    def _symbolic(self, st: _State) -> dict[str, Any]:
        st.symbolic = build_symbolic_context(st)
        return {"summary": {k: v for k, v in st.symbolic.items() if k in ("tables", "attributes", "operators", "aggregations", "groups")}}

    # -- repli quand une étape est désactivée -----------------------------------------------------------------
    def _fallback(self, name: str, st: _State) -> None:
        d = st.document
        if name == "language_detection":
            d.language = st.config.language if st.config.language in SUPPORTED else "fr"
        elif name == "unicode_normalization" and d.norm is None:
            d.norm = MappedText.identity(d.original)
        elif name == "typographic_normalization" and d.norm is None:
            d.norm = MappedText.identity(d.original)
        elif name == "tokenization":
            d.prelim_tokens = []
        elif name == "spelling_correction":
            d.working = d.norm
        elif name == "lemmatization" and not (d.wtokens):
            # aucune analyse spaCy demandée : on garde le texte de travail et une tokenisation simple
            pass

    def _result(self, st: _State, trace: list[StepTrace]) -> Analysis:
        d = st.document
        ref = st.config.reference_date or DEFAULT_REFERENCE_DATE
        return Analysis(
            original=d.original, normalized=(d.norm.text if d.norm else d.original),
            working=(d.working.text if d.working else d.original), language=d.language,
            language_detected=st.detected.get("detected"), reference_date=ref, timezone=st.config.timezone,
            tokens=d.tokens, entities=d.entities, protected=d.protected, corrections=d.corrections,
            candidates=d.candidates, schema_links=_links_on_original(d), unrecognized=st.unrecognized,
            context=st.symbolic,
            trace=trace, config=st.config)


def _wtok(t, lemma: bool = False, pos: bool = False) -> WTok:
    return WTok(i=t.i, text=t.text, start=t.idx, end=t.idx + len(t.text), lemma=(t.lemma_ or None) if lemma else None,
                pos=(t.pos_ or None) if pos else None, is_stop=t.is_stop, is_punct=t.is_punct, is_space=t.is_space,
                like_num=t.like_num)


# -- résolution d'ambiguïtés ---------------------------------------------------------------------------------------
def _links_on_original(d: Any) -> list[Any]:
    """Liens exposés en positions du texte original (comme les candidats) ; le fragment de travail (corrigé) est
    gardé en métadonnée. En interne, les extracteurs travaillent sur le texte de travail."""
    if d.working is None:
        return list(d.schema_links)
    out = []
    for l in d.schema_links:
        a, b = d.original_span(l.start, l.end)
        out.append(l.model_copy(update={"start": a, "end": b, "raw_text": d.original[a:b],
                                         "metadata": {**l.metadata, "working_text": l.raw_text}}))
    return out


def split_aggregation_edges(candidates: list[SymbolCandidate]) -> list[SymbolCandidate]:
    """« le montant total des commandes » : un lien d'attribut qui englobe un mot d'agrégation à son bord
    (« montant total » -> Orders.total) masquerait la somme demandée. L'attribut est raccourci (« montant ») pour
    que l'agrégation (« total ») reste une interprétation à part entière ; le lien d'origine est gardé en métadonnée."""
    aggs = [c for c in candidates if c.type == "AGGREGATION"]
    out = list(candidates)
    for c in candidates:
        if c.type != "ATTRIBUTE" or c.status == "manual":
            continue
        for g in aggs:
            if g.start == c.start and g.end < c.end:
                cut = c.raw_text[g.end - c.start:]
                lead = len(cut) - len(cut.lstrip())
                start, end, text = g.end + lead, c.end, cut.strip()
            elif g.end == c.end and g.start > c.start:
                start, end, text = c.start, c.start + len(c.raw_text[:g.start - c.start].rstrip()), \
                    c.raw_text[:g.start - c.start].strip()
            else:
                continue
            if len(text) < 3:
                continue
            out[out.index(c)] = c.model_copy(deep=True, update={
                "id": f"{c.id}:trim{start}-{end}", "start": start, "end": end, "raw_text": text,
                "metadata": {**c.metadata, "trimmed_from": {"id": c.id, "raw_text": c.raw_text}}})
            break
    return out


def resolve_ambiguities(candidates: list[SymbolCandidate]) -> dict[str, list[str]]:
    """Regroupe les candidats qui se chevauchent ; désigne l'interprétation préférée par règles explicites.

    Clé de tri (décroissante) : indice manuel (`rank_hint`), longueur du fragment, priorité du type,
    candidat non « alternatif », table déjà mentionnée dans la question.
    """
    n = len(candidates)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    order = sorted(range(n), key=lambda i: (candidates[i].start, candidates[i].end))
    active: list[int] = []
    for i in order:
        active = [j for j in active if candidates[j].end > candidates[i].start]
        for j in active:
            parent[find(i)] = find(j)
        active.append(i)
    members: dict[int, list[int]] = {}
    for i in range(n):
        members.setdefault(find(i), []).append(i)

    table_spans = [(c.normalized_value["table"], c.start, c.end) for c in candidates if c.type == "TABLE"]

    def key(c: SymbolCandidate):
        # bonus : l'attribut appartient à une table mentionnée ailleurs dans la question
        table_bonus = int(c.type == "ATTRIBUTE" and any(
            t == c.normalized_value.get("table") and (e <= c.start or s >= c.end) for t, s, e in table_spans))
        origin = int(c.metadata.get("origin") in ("name", "display_name"))
        return (c.metadata.get("rank_hint", 0), c.end - c.start, TYPE_PRIORITY.get(c.type, 0), origin,
                -int(bool(c.metadata.get("alternative"))), table_bonus, -_STATUS_ORDER.get(c.status, 1))

    groups: dict[str, list[str]] = {}
    gid = 0
    for idx in sorted(members.values(), key=lambda m: min(candidates[i].start for i in m)):
        cs = [candidates[i] for i in idx]
        if len(cs) == 1:
            cs[0].group, cs[0].preferred = None, True
            continue
        gid += 1
        name = f"g{gid}"
        ranked = sorted(cs, key=lambda c: (tuple(-x for x in key(c)), c.id))
        best = ranked[0]
        contains_all = all(best.start <= o.start and o.end <= best.end and (o.end - o.start) < (best.end - best.start)
                           for o in ranked[1:])
        for c in ranked:
            c.group, c.preferred = name, c is best
            if c.status != "manual":
                c.status = "certain" if (c is best and contains_all and c.status == "certain") else "hypothesis"
        if best.metadata.get("rank_hint", 0) < 0:
            pass
        groups[name] = [c.id for c in ranked]
    return groups


def build_symbolic_context(st: _State) -> dict[str, Any]:
    d = st.document
    cands = d.candidates
    preferred = [c for c in cands if c.preferred]
    ref = st.config.reference_date or DEFAULT_REFERENCE_DATE
    by_type: dict[str, list[str]] = {}
    for c in cands:
        by_type.setdefault(c.type, []).append(c.id)
    groups: dict[str, list[str]] = {}
    for c in cands:
        if c.group:
            groups.setdefault(c.group, []).append(c.id)
    return {
        "version": 1, "question": d.original, "normalized": d.norm.text if d.norm else d.original,
        "working": d.working.text if d.working else d.original, "language": d.language,
        "reference_date": ref.isoformat(), "timezone": st.config.timezone,
        "candidates": [c.model_dump() for c in cands], "selected": [c.id for c in preferred], "by_type": by_type,
        "groups": groups,
        "tables": sorted({c.normalized_value["table"] for c in preferred if c.type == "TABLE"}),
        "attributes": sorted({c.normalized_value["qualified"] for c in preferred if c.type == "ATTRIBUTE"}),
        "concepts": sorted({c.normalized_value["concept"] for c in preferred if c.type == "CONCEPT"}),
        "relationships": sorted({c.normalized_value["relationship"] for c in preferred if c.type == "RELATIONSHIP"}),
        "operators": [c.normalized_value["name"] for c in preferred if c.type == "OPERATOR"],
        "aggregations": [c.normalized_value["name"] for c in preferred if c.type == "AGGREGATION"],
        "values": [{"id": c.id, "type": c.type, "value": c.normalized_value} for c in preferred
                   if c.type in ("INTEGER", "DECIMAL", "MONEY", "PERCENT", "QUANTITY", "DURATION", "DATE",
                                 "DATE_RANGE", "TIME", "BOOLEAN", "TEXT", "ENTITY")],
        "corrections": [c.model_dump() for c in d.corrections if c.applied],
        "schema_links": [l.model_dump() for l in _links_on_original(d)],
        "unrecognized": st.unrecognized,
    }
