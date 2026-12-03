"""Profil des colonnes d'une base : ce que le contenu dit des comparaisons plausibles.

Utilisé pour lier une valeur numérique de la question à une colonne : « teachers aged 32 » ne se compare pas à
`Teacher_ID` (valeurs 1 à 7), et « in 2014 » peut viser une colonne texte qui ne contient que des années. Aucune
connaissance du domaine : seulement des statistiques lues dans la base.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

NUMERIC = ("INTEGER", "FLOAT")


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def column_profiles(db_path: Path | str, schema: Any) -> dict[str, dict[str, Any]]:
    """`Table.col` -> {numeric, numeric_text, min, max, distinct} pour les colonnes numériques ou à texte numérique."""
    out: dict[str, dict[str, Any]] = {}
    try:
        con = sqlite3.connect(f"file:{Path(db_path)}?mode=ro", uri=True)
    except sqlite3.Error:
        return out
    try:
        for e in schema.entities:
            for a in e.attributes:
                if a.type not in NUMERIC and a.type != "TEXT":
                    continue
                t, c = _q(e.name), _q(a.name)
                try:
                    if a.type == "TEXT":
                        # texte purement numérique (années, codes chiffrés) : toutes les valeurs non vides sont des nombres
                        n, bad = con.execute(
                            f"SELECT COUNT({c}), SUM(CASE WHEN trim({c}) = '' OR trim({c}) GLOB '*[^0-9.+-]*' "
                            f"THEN 1 ELSE 0 END) FROM {t} WHERE {c} IS NOT NULL").fetchone()
                        if not n or bad:
                            continue
                        expr = f"CAST({c} AS REAL)"
                    else:
                        expr = c
                    lo, hi, d = con.execute(
                        f"SELECT MIN({expr}), MAX({expr}), COUNT(DISTINCT {c}) FROM {t} "
                        f"WHERE {c} IS NOT NULL AND typeof({c}) IN ('integer', 'real', 'text')").fetchone()
                except sqlite3.Error:
                    continue
                if lo is None or not isinstance(lo, (int, float)) or not isinstance(hi, (int, float)):
                    continue
                out[f"{e.name}.{a.name}"] = {"numeric_text": a.type == "TEXT", "min": lo, "max": hi, "distinct": d}
    finally:
        con.close()
    return out


def plausible(value: Any, profile: dict[str, Any] | None) -> bool:
    """Une valeur numérique est plausible pour une colonne si elle tombe dans sa plage, élargie de son étendue
    (« plus de 10 000 produits » reste comparable à une colonne qui va jusqu'à 8 000)."""
    if profile is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return True
    lo, hi = profile["min"], profile["max"]
    span = max(hi - lo, abs(hi) * 0.5, 1)
    return lo - span <= value <= hi + span
