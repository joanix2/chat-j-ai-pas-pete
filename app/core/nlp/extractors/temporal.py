"""Extracteurs temporels : dates, heures, intervalles (dateparser + règles, voir normalization/dates.py)."""
from __future__ import annotations

import regex

from ..document import Document, ExtractionContext
from ..models import SymbolCandidate
from .base import BaseExtractor, temporals_of

# Mots qui, juste avant une année isolée, confirment qu'il s'agit bien d'une période (« en 2023 »).
_YEAR_CUES = {"fr": r"(?:en|de|depuis|durant|pendant|avant|après|apres|pour|année|annee|millésime)",
              "en": r"(?:in|of|since|during|before|after|for|year|until|by)"}


class DateExtractor(BaseExtractor):
    name = "DateExtractor"
    produces = ("DATE", "TIME")
    description = "Dates et heures, absolues ou relatives à la date de référence (dateparser, règles FR/EN)."

    def extract(self, document: Document, context: ExtractionContext) -> list[SymbolCandidate]:
        out = []
        for t in temporals_of(document, context):
            if t.kind == "range":
                continue
            kind = "TIME" if t.kind == "time" else "DATE"
            value = t.value.get("time") if kind == "TIME" else (t.value.get("datetime") or t.value.get("date"))
            out.append(document.candidate(
                type=kind, start=t.start, end=t.end, normalized_value=value, source=t.method, extractor=self.name,
                metadata={"pattern": t.pattern, "granularity": t.value.get("granularity"), **t.details,
                          "reference_date": context.reference.date().isoformat()}))
        return out


class DateRangeExtractor(BaseExtractor):
    name = "DateRangeExtractor"
    produces = ("DATE_RANGE",)
    description = "Intervalles et périodes (« le mois dernier », « depuis janvier », « entre mars et mai »)."

    def extract(self, document: Document, context: ExtractionContext) -> list[SymbolCandidate]:
        out = []
        cue = regex.compile(rf"(?<![\w]){_YEAR_CUES.get(context.language, _YEAR_CUES['fr'])}\s+$", regex.IGNORECASE)
        for t in temporals_of(document, context):
            if t.kind != "range":
                continue
            md = {"pattern": t.pattern, "reference_date": context.reference.date().isoformat(), **t.details}
            status = "certain"
            if t.pattern == "year" and not cue.search(document.text[: t.start]):
                # année nue (« 2000 produits ») : plus probablement un nombre
                status, md["ambiguity"] = "hypothesis", "année sans mot introducteur : peut être un simple nombre"
                md["rank_hint"] = -100
            out.append(document.candidate(type="DATE_RANGE", start=t.start, end=t.end, normalized_value=t.value,
                                          source=t.method, extractor=self.name, metadata=md, status=status))
        return out
