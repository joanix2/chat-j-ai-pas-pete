"""Dates, heures et périodes : motifs FR/EN déterministes + dateparser pour les dates absolues et relatives.

Tout est calculé à partir d'une date de référence et d'un fuseau explicites (reproductibilité). Une date sans
année est résolue vers le passé le plus proche (« janvier » = le dernier janvier échu). Limites : pas de
résolution des expressions vagues (« récemment », « bientôt »), semaines ISO (lundi–dimanche).
"""
from __future__ import annotations

import calendar
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import dateparser
import regex
from dateutil.relativedelta import relativedelta

from .numbers import NumberSpan, find_numbers

_FR_MONTHS = {"janvier": 1, "janv": 1, "février": 2, "fevrier": 2, "févr": 2, "fevr": 2, "mars": 3, "avril": 4,
              "avr": 4, "mai": 5, "juin": 6, "juillet": 7, "juil": 7, "août": 8, "aout": 8, "septembre": 9,
              "sept": 9, "octobre": 10, "oct": 10, "novembre": 11, "nov": 11, "décembre": 12, "decembre": 12,
              "déc": 12, "dec": 12}
_EN_MONTHS = {"january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3, "april": 4, "apr": 4, "may": 5,
              "june": 6, "jun": 6, "july": 7, "jul": 7, "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
              "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12}
MONTHS = {"fr": _FR_MONTHS, "en": _EN_MONTHS}
_PERIODS = {"mois": "month", "semaine": "week", "année": "year", "annee": "year", "an": "year", "trimestre": "quarter",
            "month": "month", "week": "week", "year": "year", "quarter": "quarter"}
_UNITS = {"jour": "day", "jours": "day", "semaine": "week", "semaines": "week", "mois": "month", "an": "year",
          "ans": "year", "année": "year", "années": "year", "annee": "year", "annees": "year", "day": "day",
          "days": "day", "week": "week", "weeks": "week", "month": "month", "months": "month", "year": "year",
          "years": "year", "heure": "hour", "heures": "hour", "hour": "hour", "hours": "hour"}
_ORD = {"premier": 1, "1er": 1, "première": 1, "deuxième": 2, "second": 2, "seconde": 2, "2e": 2, "2ème": 2,
        "troisième": 3, "3e": 3, "3ème": 3, "quatrième": 4, "4e": 4, "4ème": 4, "first": 1, "third": 3,
        "fourth": 4, "1st": 1, "2nd": 2, "3rd": 3, "4th": 4}
_DAY_WORDS = {"hier": -1, "aujourd'hui": 0, "demain": 1, "avant-hier": -2, "après-demain": 2, "apres-demain": 2,
              "yesterday": -1, "today": 0, "tomorrow": 1, "day before yesterday": -2, "day after tomorrow": 2}
_FLAGS = regex.IGNORECASE | regex.UNICODE


@dataclass
class TemporalMatch:
    start: int
    end: int
    text: str
    kind: str  # date | time | range
    value: dict[str, Any]
    method: str  # dateparser | calendar | pattern
    pattern: str
    details: dict[str, Any] = field(default_factory=dict)


def localize(ref_date: date, tz: str) -> datetime:
    return datetime.combine(ref_date, time(0, 0), tzinfo=ZoneInfo(tz))


def _month_alt(lang: str) -> str:
    names = sorted(MONTHS[lang], key=len, reverse=True)
    parts = [regex.escape(n) for n in names if not (lang == "en" and n == "may")]
    if lang == "en":
        parts.append("(?-i:May)")
    return "|".join(parts)


def _abbreviations(lang: str) -> set[str]:
    longest: dict[int, str] = {}
    for name, n in MONTHS[lang].items():
        if len(name) > len(longest.get(n, "")):
            longest[n] = name
    return {k for k in MONTHS[lang] if k not in longest.values()}


def _iso(d: date) -> str:
    return d.isoformat()


def _parse(text: str, lang: str, ref: datetime, tz: str) -> datetime | None:
    return dateparser.parse(text, languages=[lang], settings={
        "RELATIVE_BASE": ref.replace(tzinfo=None), "TIMEZONE": tz, "RETURN_AS_TIMEZONE_AWARE": False,
        "PREFER_DATES_FROM": "past", "PREFER_DAY_OF_MONTH": "first", "DATE_ORDER": "DMY" if lang == "fr" else "MDY"})


def _past_year(month: int, day: int, ref: date) -> int:
    return ref.year if (month, day) <= (ref.month, ref.day) else ref.year - 1


def period_range(kind: str, anchor: date, offset: int = 0) -> tuple[date, date]:
    """Période calendaire contenant `anchor` décalée de `offset` périodes (bornes incluses)."""
    if kind == "month":
        first = anchor.replace(day=1) + relativedelta(months=offset)
        return first, first.replace(day=calendar.monthrange(first.year, first.month)[1])
    if kind == "year":
        y = anchor.year + offset
        return date(y, 1, 1), date(y, 12, 31)
    if kind == "week":
        first = anchor - timedelta(days=anchor.weekday()) + timedelta(weeks=offset)
        return first, first + timedelta(days=6)
    if kind == "quarter":
        q = (anchor.month - 1) // 3 + offset
        y, q = anchor.year + q // 4, q % 4
        first = date(y, q * 3 + 1, 1)
        last = first + relativedelta(months=3, days=-1)
        return first, last
    raise ValueError(kind)


def _range(start: date, end: date, gran: str, **extra: Any) -> dict[str, Any]:
    """Période calendaire. `start` et `end` sont deux jours inclus ; `end_exclusive` (= `end` + 1 jour) est la borne
    utilisée par `BetweenDates` : l'intervalle compilé est semi-ouvert, `start <= x < end_exclusive`, ce qui reste
    exact pour les colonnes DATETIME (toute heure du dernier jour est incluse)."""
    return {"start": _iso(start), "end": _iso(end), "end_exclusive": _iso(end + timedelta(days=1)), "granularity": gran,
            "open_end": False, "open_start": False, **extra}


def _date_value(dt: datetime, gran: str = "day", with_time: bool = False) -> dict[str, Any]:
    return {"date": _iso(dt.date()), "datetime": dt.isoformat() if with_time else None, "granularity": gran}


def _patterns(lang: str) -> list[tuple[str, str]]:
    m = _month_alt(lang)
    common = [
        ("iso", r"(?<![\d-])\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?(?![\d-])"),
        ("slash", r"(?<![\d/.])\d{1,2}[/.]\d{1,2}[/.]\d{2,4}(?![\d/])"),
        ("time24", r"(?<![\d:.])(?:[01]?\d|2[0-3]):[0-5]\d(?::[0-5]\d)?(?![\d:])"),
    ]
    if lang == "fr":
        return common + [
            ("dmy", rf"\b(?:1er|\d{{1,2}})\s+(?:{m})\b\.?(?:\s+\d{{4}})?"),
            ("month_year", rf"\b(?:{m})\b\.?\s+\d{{4}}\b"),
            ("month", rf"(?<![\w-])(?:{m})(?![\w-])\.?"),
            ("quarter_code", r"\b[TQ]\s?([1-4])(?:\s*(\d{4}))?\b"),
            ("quarter_word", r"\b(premier|1er|deuxième|second|2e|2ème|troisième|3e|3ème|quatrième|4e|4ème)\s+trimestre"
                             r"(?:\s+(?:de\s+)?(\d{4}))?"),
            ("rel_day", r"\b(?:avant-hier|après-demain|apres-demain|hier|aujourd'hui|demain)(?![\w-])"),
            ("rel_period", r"\b(?:(?:le|la|l')\s?)?(mois|semaine|année|annee|an|trimestre)\s+"
                           r"(dernier|dernière|derniere|passé|passée|passe|précédent|précédente|prochain|prochaine)\b"),
            ("this_period", r"\b(?:ce|cette)\s+(mois|semaine|année|annee|trimestre)(?:-ci)?\b"),
            ("time_h", r"(?<![\d:.])(?:[01]?\d|2[0-3])\s?h\s?(?:[0-5]\d)?(?![\w])"),
            ("year", r"(?<![\d.,/-])(?:19|20)\d{2}(?![\d/-])"),
        ]
    return common + [
        ("mdy", rf"\b(?:{m})\b\.?\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?\b"),
        ("dmy", rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:{m})\b\.?(?:,?\s+\d{{4}})?"),
        ("month_year", rf"\b(?:{m})\b\.?\s+\d{{4}}\b"),
        ("month", rf"(?<![\w-])(?:{m})(?![\w-])\.?"),
        ("quarter_code", r"\b[Qq]\s?([1-4])(?:\s*(\d{4}))?\b"),
        ("quarter_word", r"\b(first|second|third|fourth|1st|2nd|3rd|4th)\s+quarter(?:\s+(?:of\s+)?(\d{4}))?"),
        ("rel_day", r"\b(?:day before yesterday|day after tomorrow|yesterday|today|tomorrow)\b"),
        ("rel_period", r"\b(last|previous|next)\s+(month|week|year|quarter)\b"),
        ("this_period", r"\b(?:this|current)\s+(month|week|year|quarter)\b"),
        ("time_ampm", r"\b(?:1[0-2]|0?[1-9])(?::[0-5]\d)?\s?(?:am|pm)\b"),
        ("year", r"(?<![\d.,/-])(?:19|20)\d{2}(?![\d/-])"),
    ]


_STANDALONE_YEAR_MARKERS = regex.compile(
    r"(?:\ben|\bin|\bdepuis|\bsince|\bde|\bof|année|year|durant|pendant|during|avant|before|après|after|"
    r"jusqu'en|until|from|à partir de)\s+$", _FLAGS)


def find_temporal(text: str, lang: str, ref: datetime, tz: str) -> list[TemporalMatch]:
    """Fragments temporels résolus, sans chevauchement interne (le plus long gagne), avec prépositions
    « depuis/avant/après » et intervalles « du … au … » composés."""
    ref_date = ref.date()
    raw: list[TemporalMatch] = []
    for name, pat in _patterns(lang):
        for mt in regex.finditer(pat, text, _FLAGS):
            tm = _resolve(name, mt, text, lang, ref, tz)
            if tm is not None:
                raw.append(tm)
    raw.extend(_numeric_relative(text, lang, ref, tz))
    raw.sort(key=lambda t: (-(t.end - t.start), t.start))
    kept: list[TemporalMatch] = []
    for t in raw:
        if all(t.end <= k.start or t.start >= k.end for k in kept):
            kept.append(t)
    kept.sort(key=lambda t: t.start)
    kept = _compose(text, lang, kept, ref_date)
    return kept


def _resolve(name: str, mt: regex.Match, text: str, lang: str, ref: datetime, tz: str) -> TemporalMatch | None:
    s, e = mt.start(), mt.end()
    frag = mt.group(0)
    months = MONTHS[lang]
    if frag.endswith("."):  # le point n'appartient qu'aux abréviations (« janv. »), pas à la fin de phrase
        last = regex.findall(r"[^\W\d_]+", frag)[-1].lower()
        if last not in _abbreviations(lang):
            frag, e = frag[:-1], e - 1
    ref_date = ref.date()

    def mk(kind: str, value: dict[str, Any], method: str, **details: Any) -> TemporalMatch:
        return TemporalMatch(s, e, frag, kind, value, method, name, details)

    if name in ("iso", "slash", "dmy", "mdy", "rel_day"):
        probe = frag
        if name == "rel_day":
            probe = frag
        dt = _parse(probe, lang, ref, tz)
        if dt is None:
            return None
        has_time = name == "iso" and len(frag) > 10
        gran = "day"
        details: dict[str, Any] = {}
        if name in ("dmy", "mdy") and not regex.search(r"\d{4}", frag):
            dt = _implicit_year(dt, ref_date)
            details["year_inferred"] = True
        return mk("date", _date_value(dt, gran, has_time), "dateparser", **details)
    if name == "time24" or name == "time_h" or name == "time_ampm":
        t = _parse_time(frag, name)
        return mk("time", {"time": t}, "pattern") if t else None
    if name == "month_year":
        parts = regex.match(r"(?P<m>[^\W\d_]+)\.?\s+(?P<y>\d{4})", frag, _FLAGS)
        if not parts:
            return None
        mon = months.get(parts["m"].lower().rstrip("."))
        if mon is None:
            return None
        first = date(int(parts["y"]), mon, 1)
        a, b = period_range("month", first)
        return mk("range", _range(a, b, "month"), "calendar")
    if name == "month":
        mon = months.get(frag.lower().rstrip("."))
        if mon is None:
            return None
        y = _past_year(mon, 1, ref_date)
        a, b = period_range("month", date(y, mon, 1))
        return mk("range", _range(a, b, "month"), "calendar", year_inferred=True)
    if name == "year":
        y = int(frag)
        marker = bool(_STANDALONE_YEAR_MARKERS.search(text[max(0, s - 24):s]))
        return mk("range", _range(date(y, 1, 1), date(y, 12, 31), "year"), "calendar", standalone=not marker)
    if name == "quarter_code":
        q = int(mt.group(1))
        y = int(mt.group(2)) if mt.group(2) else (ref_date.year if (q - 1) * 3 + 1 <= ref_date.month else ref_date.year - 1)
        a, b = period_range("quarter", date(y, (q - 1) * 3 + 1, 1))
        return mk("range", _range(a, b, "quarter"), "calendar", year_inferred=mt.group(2) is None)
    if name == "quarter_word":
        q = _ORD[mt.group(1).lower()]
        y = int(mt.group(2)) if mt.group(2) else (ref_date.year if (q - 1) * 3 + 1 <= ref_date.month else ref_date.year - 1)
        a, b = period_range("quarter", date(y, (q - 1) * 3 + 1, 1))
        return mk("range", _range(a, b, "quarter"), "calendar", year_inferred=mt.group(2) is None)
    if name == "rel_period":
        if lang == "fr":
            kind, word = _PERIODS[mt.group(1).lower()], mt.group(2).lower()
            off = 1 if word.startswith("prochain") else -1
        else:
            word, kind = mt.group(1).lower(), _PERIODS[mt.group(2).lower()]
            off = 1 if word == "next" else -1
        a, b = period_range(kind, ref_date, off)
        return mk("range", _range(a, b, kind), "calendar", offset=off)
    if name == "this_period":
        kind = _PERIODS[(mt.group(1)).lower()]
        a, b = period_range(kind, ref_date, 0)
        return mk("range", _range(a, b, kind), "calendar", offset=0)
    return None


def _implicit_year(dt: datetime, ref: date) -> datetime:
    d = dt.date()
    # dateparser place l'année de référence ; on ramène au passé le plus proche
    return dt.replace(year=d.year - 1) if d > ref else dt


def _parse_time(frag: str, name: str) -> str | None:
    f = frag.lower().replace(" ", "")
    try:
        if name == "time24":
            parts = [int(p) for p in f.split(":")]
            h, mi, sec = (parts + [0, 0])[:3]
        elif name == "time_h":
            h_part, _, m_part = f.partition("h")
            h, mi, sec = int(h_part), int(m_part or 0), 0
        else:
            ampm = f[-2:]
            body = f[:-2]
            h_s, _, m_s = body.partition(":")
            h, mi, sec = int(h_s) % 12 + (12 if ampm == "pm" else 0), int(m_s or 0), 0
        return time(h, mi, sec).isoformat()
    except ValueError:
        return None


def _numeric_relative(text: str, lang: str, ref: datetime, tz: str) -> list[TemporalMatch]:
    """« il y a 3 jours », « dans deux semaines », « les 7 derniers jours », « 3 days ago », « in 2 weeks »."""
    out: list[TemporalMatch] = []
    ref_date = ref.date()
    unit_alt = "|".join(sorted(map(regex.escape, _UNITS), key=len, reverse=True))
    for n in find_numbers(text, lang):
        if not isinstance(n.value, (int, float)) or n.value < 0 or n.kind == "fraction":
            continue
        before, after = text[:n.start], text[n.end:]
        count = int(n.value)
        if lang == "fr":
            m1 = regex.search(r"\b(il y a|dans)\s+$", before, _FLAGS)
            m2 = regex.match(rf"\s+({unit_alt})\b", after, _FLAGS)
            m3 = regex.search(r"\b(?:les|durant les|pendant les)\s+$", before, _FLAGS)
            m4 = regex.match(rf"\s+derni[eè]re?s?\s+({unit_alt})\b", after, _FLAGS)
            rel = (m1, m2, -1 if m1 and m1.group(1) == "il y a" else 1) if m1 and m2 else None
            last_n = (m3, m4) if m3 and m4 else None
        else:
            m1 = regex.search(r"\b(in)\s+$", before, _FLAGS)
            m2 = regex.match(rf"\s+({unit_alt})(\s+ago)?\b", after, _FLAGS)
            m3 = regex.search(r"\b(?:the\s+)?(?:last|past)\s+$", before, _FLAGS)
            m4 = regex.match(rf"\s+({unit_alt})\b", after, _FLAGS)
            if m2 and m2.group(2):
                rel = (None, m2, -1)
            elif m1 and m2:
                rel = (m1, m2, 1)
            else:
                rel = None
            last_n = (m3, m4) if m3 and m4 else None
        if rel:
            a, b, sign = rel
            unit = _UNITS[b.group(1).lower()]
            start = a.start() if a else n.start
            end = n.end + b.end()
            target = ref + _delta(unit, sign * count)
            frag = text[start:end]
            if unit == "hour":
                out.append(TemporalMatch(start, end, frag, "date", _date_value(target, "hour", True), "calendar",
                                         "relative_offset", {"offset": sign * count, "unit": unit}))
            else:
                out.append(TemporalMatch(start, end, frag, "date", _date_value(target, unit), "calendar",
                                         "relative_offset", {"offset": sign * count, "unit": unit}))
        elif last_n:
            a, b = last_n
            unit = _UNITS[b.group(1).lower()]
            start, end = a.start(), n.end + b.end()
            begin = (ref - _delta(unit, count)).date()
            out.append(TemporalMatch(start, end, text[start:end], "range",
                                     _range(begin, ref_date, unit, rolling=True), "calendar", "last_n",
                                     {"count": count, "unit": unit}))
    return out


def _delta(unit: str, n: int):
    return {"day": timedelta(days=n), "hour": timedelta(hours=n), "week": timedelta(weeks=n),
            "month": relativedelta(months=n), "year": relativedelta(years=n)}[unit]


_SINCE = {"fr": r"(?:depuis(?:\s+le)?|à partir d(?:u|e|')\s?(?:le\s+)?|dès(?:\s+le)?)\s+$", "en": r"(?:since|from|starting(?:\s+from)?)\s+$"}
_BEFORE = {"fr": r"(?:avant(?:\s+le)?|jusqu'(?:au|à|en)\s?(?:le\s+)?)\s+$", "en": r"(?:before|until|up to)\s+$"}
_AFTER = {"fr": r"(?:après(?:\s+le)?)\s+$", "en": r"(?:after)\s+$"}
_INTERVAL_START = {"fr": r"(?:du|entre(?:\s+le)?)\s+$", "en": r"(?:from|between)\s+$"}
# « du 1 au 30 novembre 2026 » : jour de début nu, mois et année portés par la borne de fin
_DAY_INTERVAL = {"fr": r"(?:du|entre\s+le)\s+(\d{1,2})(?:er)?\s+(?:au|et\s+le)\s+$",
                 "en": r"(?:from|between)\s+(\d{1,2})(?:st|nd|rd|th)?\s+(?:to|and)\s+$"}
_INTERVAL_MID = {"fr": r"^\s+(?:au|à|et)\s+(?:le\s+)?$", "en": r"^\s+(?:to|and|until)\s+(?:the\s+)?$"}


def _bounds(t: TemporalMatch) -> tuple[date, date]:
    if t.kind == "range":
        return date.fromisoformat(t.value["start"]), date.fromisoformat(t.value["end"])
    d = date.fromisoformat(t.value["date"])
    return d, d


def _compose(text: str, lang: str, items: list[TemporalMatch], ref_date: date) -> list[TemporalMatch]:
    """Prépositions de borne (depuis/avant/après) et intervalles (du … au …, between … and …)."""
    out: list[TemporalMatch] = []
    i = 0
    while i < len(items):
        t = items[i]
        day = regex.search(_DAY_INTERVAL.get(lang, _DAY_INTERVAL["fr"]), text[:t.start], _FLAGS) \
            if t.kind == "date" else None
        if day:
            b = date.fromisoformat(t.value["date"])
            try:
                a = b.replace(day=int(day.group(1)))
            except ValueError:
                a = None
            if a is not None and a <= b:
                out.append(TemporalMatch(day.start(), t.end, text[day.start():t.end], "range",
                                         _range(a, b, "interval"), "calendar", "day_interval",
                                         {"from": day.group(1), "to": t.text}))
                i += 1
                continue
        if t.kind in ("date", "range") and i + 1 < len(items) and items[i + 1].kind in ("date", "range"):
            u = items[i + 1]
            pre = regex.search(_INTERVAL_START[lang], text[:t.start], _FLAGS)
            mid = regex.match(_INTERVAL_MID[lang], text[t.end:u.start], _FLAGS)
            if pre and mid:
                a, _ = _bounds(t)
                _, b = _bounds(u)
                if a > b and t.details.get("year_inferred"):
                    a = a - relativedelta(years=1)
                out.append(TemporalMatch(pre.start(), u.end, text[pre.start():u.end], "range",
                                         _range(a, b, "interval"), "calendar", "interval",
                                         {"from": t.text, "to": u.text}))
                i += 2
                continue
        if t.kind in ("date", "range"):
            before = text[:t.start]
            for rx, rel in ((_SINCE[lang], "since"), (_BEFORE[lang], "before"), (_AFTER[lang], "after")):
                pre = regex.search(rx, before, _FLAGS)
                if not pre:
                    continue
                a, b = _bounds(t)
                if rel == "since":
                    val = _range(a, ref_date, "since", open_end=True, relation="since")
                elif rel == "before":
                    val = _range(date.min.replace(year=1900), a - timedelta(days=1), "before", open_start=True,
                                 relation="before")
                else:
                    val = _range(b + timedelta(days=1), ref_date, "after", open_end=True, relation="after")
                out.append(TemporalMatch(pre.start(), t.end, text[pre.start():t.end], "range", val, "calendar",
                                         f"{rel}+{t.pattern}", {"anchor": t.text, "relation": rel}))
                break
            else:
                out.append(t)
        else:
            out.append(t)
        i += 1
    return out
