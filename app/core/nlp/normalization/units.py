"""Unités physiques : lexique FR/EN, normalisation vers des unités canoniques configurables (Pint)."""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import regex

from ..models import DEFAULT_CANONICAL_UNITS

# forme de surface (minuscule) -> nom Pint ; les formes d'une lettre exigent un nombre juste avant (voir extracteur)
_UNITS: dict[str, str] = {}


def _add(names: str, unit: str) -> None:
    for n in names.split("|"):
        _UNITS[n] = unit


_add("kilogramme|kilogrammes|kilogram|kilograms|kilo|kilos|kg", "kilogram")
_add("gramme|grammes|gram|grams|g", "gram")
_add("milligramme|milligrammes|milligram|milligrams|mg", "milligram")
_add("tonne|tonnes", "metric_ton")
_add("pound|pounds|lb|lbs", "pound")
_add("ounce|ounces|oz|once|onces", "ounce")
_add("mètre|mètres|metre|metres|meter|meters|m", "meter")
_add("kilomètre|kilomètres|kilometre|kilometres|kilometer|kilometers|km", "kilometer")
_add("centimètre|centimètres|centimetre|centimetres|centimeter|centimeters|cm", "centimeter")
_add("millimètre|millimètres|millimetre|millimetres|millimeter|millimeters|mm", "millimeter")
_add("mile|miles|mi", "mile")
_add("pied|pieds|foot|feet|ft", "foot")
_add("pouce|pouces|inch|inches", "inch")
_add("litre|litres|liter|liters|l", "liter")
_add("millilitre|millilitres|milliliter|milliliters|ml", "milliliter")
_add("centilitre|centilitres|centiliter|centiliters|cl", "centiliter")
_add("gallon|gallons|gal", "gallon")
_add("°c|degré celsius|degrés celsius|degre celsius|degres celsius|celsius|degrees celsius|degree celsius", "degree_Celsius")
_add("°f|fahrenheit|degrés fahrenheit|degres fahrenheit|degrees fahrenheit", "degree_Fahrenheit")
_add("kelvin|kelvins", "kelvin")
_add("m²|m2|mètre carré|mètres carrés|metre carre|metres carres|square meter|square meters", "meter ** 2")
_add("km²|km2|kilomètre carré|kilomètres carrés|square kilometer|square kilometers", "kilometer ** 2")
_add("cm²|cm2", "centimeter ** 2")
_add("hectare|hectares|ha", "hectare")
_add("km/h|kmh|kph|kilomètre par heure|kilomètres par heure|kilometers per hour", "kilometer / hour")
_add("m/s|mètre par seconde|mètres par seconde|meters per second", "meter / second")
_add("mph|miles per hour|miles par heure", "mile / hour")
_add("nœud|nœuds|noeud|noeuds|knot|knots|kt", "knot")

_TIME: dict[str, str] = {}
for _names, _u in (("seconde|secondes|second|seconds|sec|s", "second"), ("minute|minutes|min|mins", "minute"),
                   ("heure|heures|hour|hours|h", "hour"), ("jour|jours|day|days|j", "day"),
                   ("semaine|semaines|week|weeks", "week"), ("mois|month|months", "month"),
                   ("an|ans|année|années|annee|annees|year|years", "year")):
    for _n in _names.split("|"):
        _TIME[_n] = _u

_DIMENSIONS = {"[length]": "length", "[mass]": "mass", "[length] ** 3": "volume", "[temperature]": "temperature",
               "[length] ** 2": "area", "[length] / [time]": "speed", "[time]": "time"}
_ISO = {"second": "S", "minute": "M", "hour": "H", "day": "D", "week": "W", "month": "M", "year": "Y"}


def _alternation(forms) -> str:
    return "|".join(regex.escape(f) for f in sorted(forms, key=len, reverse=True))


# unité de quantité (hors temps, traité par `DurationExtractor`) ; frontière : pas de lettre/²/apostrophe collée
QUANTITY_RE = regex.compile(rf"(?P<unit>{_alternation(_UNITS)})(?![\w²'])", regex.IGNORECASE)
TIME_RE = regex.compile(rf"(?P<unit>{_alternation(_TIME)})(?![\w'])", regex.IGNORECASE)


@lru_cache(maxsize=1)
def registry():
    import pint

    return pint.UnitRegistry()


def pint_unit(surface: str) -> str | None:
    return _UNITS.get(surface.lower())


def time_unit(surface: str) -> str | None:
    return _TIME.get(surface.lower())


def dimension_of(unit: str) -> str:
    dim = str(registry().Quantity(1, unit).dimensionality)
    return _DIMENSIONS.get(dim, dim)


def normalize_quantity(value: float, unit: str, canonical: dict[str, str] | None = None) -> dict[str, Any]:
    """Convertit `value unit` vers l'unité canonique de sa dimension (configurable)."""
    ureg = registry()
    q = ureg.Quantity(value, unit)
    dim = dimension_of(unit)
    target = {**DEFAULT_CANONICAL_UNITS, **(canonical or {})}.get(dim)
    conv = q.to(target) if target else q
    mag = round(float(conv.magnitude), 9)
    return {"value": mag, "unit": str(conv.units), "symbol": f"{conv.units:~P}", "dimension": dim,
            "original": {"value": value, "unit": unit}}


def normalize_duration(value: float, unit: str) -> dict[str, Any]:
    ureg = registry()
    seconds = float(ureg.Quantity(value, unit).to("second").magnitude)
    iso = f"P{value:g}{_ISO[unit]}" if unit in ("day", "week", "month", "year") else f"PT{value:g}{_ISO[unit]}"
    return {"value": value, "unit": unit, "seconds": round(seconds, 6), "iso": iso,
            "approximate": unit in ("month", "year")}
