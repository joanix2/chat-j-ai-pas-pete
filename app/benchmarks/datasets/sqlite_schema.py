"""Conversion générique d'une base relationnelle (SQLite + métadonnées facultatives) en schéma UML (`Schema`).

- entités, attributs et types : `PRAGMA table_info` (type déclaré), affiné par un type logique facultatif
  (`number`, `text`, `time`, `boolean` dans Spider) ;
- clés primaires : déclarées dans la base, complétées par les métadonnées ;
- clés étrangères : métadonnées si fournies (Spider : `tables.json` fait foi), sinon `PRAGMA foreign_key_list` ;
- cardinalités déduites quand les contraintes le permettent :
  côté cible ``1`` si la colonne FK est NOT NULL, ``0..1`` sinon (inconnu = nullable, la plupart des bases Spider ne
  déclarent pas NOT NULL) ; côté source ``0..1`` (association un-à-un) si la colonne FK est seule clé primaire ou
  UNIQUE, ``0..N`` sinon ;
- noms en langage naturel (Spider : `table_names`, `column_names`) → `display_name` et alias.

Aucune donnée n'est modifiée ; la base n'est ouverte qu'en lecture.
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from ...schema.model import Attribute, Entity, Position, Relationship, Schema


@dataclass
class ColumnHint:
    display_name: str = ""
    logical_type: str = ""   # number | text | time | boolean | others


@dataclass
class SchemaHints:
    table_display: dict[str, str] = field(default_factory=dict)           # table -> nom naturel
    columns: dict[tuple[str, str], ColumnHint] = field(default_factory=dict)
    primary_keys: set[tuple[str, str]] = field(default_factory=set)
    foreign_keys: list[tuple[str, str, str, str]] | None = None           # (table, col, table_ref, col_ref)


def _declared_type(decl: str, logical: str) -> str:
    d = decl.lower()
    intlike = bool(re.search(r"int", d))
    floatlike = bool(re.search(r"real|floa|doub|dec|numeric|number|money", d))
    if logical == "boolean" or d.startswith("bool"):
        return "BOOLEAN"
    if logical == "time" or re.search(r"date|time|year", d):
        if "time" in d and "date" in d or "timestamp" in d:
            return "DATETIME"
        return "DATE" if logical == "time" or "date" in d else "TEXT"
    if logical == "number":
        return "INTEGER" if intlike and not floatlike else "FLOAT"
    if logical == "text":
        return "TEXT"
    if intlike:
        return "INTEGER"
    if floatlike:
        return "FLOAT"
    return "TEXT"


def _layout(n: int, i: int) -> Position:
    cols = max(1, int(n ** 0.5 + 0.999))
    return Position(x=40 + (i % cols) * 260, y=40 + (i // cols) * 220)


_SPLIT = re.compile(r"[_\s]+|(?<=[a-z])(?=[A-Z])")
_SUFFIXES = {"address", "addr"}  # « email_address » -> « email »


def _words(name: str) -> list[str]:
    return [w for w in _SPLIT.split(name) if w]


def _stem(w: str) -> str:
    return w.lower().rstrip("s")


def short_aliases(table: str, column: str) -> list[str]:
    """Formes courtes d'un nom de colonne, telles qu'une question les emploie (aucun vocabulaire métier) :
    préfixe répétant la table retiré (« section_description » dans Sections -> « description »), sigle final
    retiré (« Pixel_aspect_ratio_PAR » -> « pixel aspect ratio »), suffixe générique retiré (« email_address »
    -> « email »)."""
    words = _words(column)
    out: list[str] = []
    if len(words) >= 2 and words[-1].isupper() and len(words[-1]) >= 2 and \
            words[-1].lower() == "".join(w[0] for w in words[:-1]).lower():
        words = words[:-1]
        out.append(" ".join(words).lower())
    tw = [_stem(w) for w in _words(table)]
    if len(words) > len(tw) and [_stem(w) for w in words[:len(tw)]] == tw:
        rest = words[len(tw):]
        if [w.lower() for w in rest] != ["id"]:
            out.append(" ".join(rest).lower())
    if len(words) >= 2 and words[-1].lower() in _SUFFIXES:
        out.append(" ".join(words[:-1]).lower())
    full = " ".join(_words(column)).lower()
    return [a for a in dict.fromkeys(out) if a and a != full]


def import_sqlite(path: Path, name: str, hints: SchemaHints | None = None, description: str = "") -> Schema:
    hints = hints or SchemaHints()
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        tables = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid")]
        info: dict[str, list[tuple]] = {t: con.execute(f'PRAGMA table_info("{t}")').fetchall() for t in tables}
        unique: dict[str, set[str]] = {}
        for t in tables:
            u: set[str] = set()
            for idx in con.execute(f'PRAGMA index_list("{t}")').fetchall():
                if idx[2]:  # unique
                    cols = [r[2] for r in con.execute(f'PRAGMA index_info("{idx[1]}")').fetchall()]
                    if len(cols) == 1:
                        u.add(cols[0].lower())
            unique[t] = u
        if hints.foreign_keys is None:
            fks = []
            for t in tables:
                for r in con.execute(f'PRAGMA foreign_key_list("{t}")').fetchall():
                    fks.append((t, r[3], r[2], r[4] or ""))
        else:
            fks = list(hints.foreign_keys)
    finally:
        con.close()

    lower_tables = {t.lower(): t for t in tables}
    entities: list[Entity] = []
    pk_of: dict[str, list[str]] = {}
    notnull: dict[tuple[str, str], bool] = {}
    for i, t in enumerate(tables):
        attrs = []
        pks = [r[1] for r in info[t] if r[5]] + [c for (tt, c) in hints.primary_keys if tt.lower() == t.lower()]
        pk_lower = {p.lower() for p in pks}
        pk_of[t] = sorted(pk_lower)
        for cid, col, decl, nn, _default, _pk in info[t]:
            h = hints.columns.get((t.lower(), col.lower()), ColumnHint())
            notnull[(t.lower(), col.lower())] = bool(nn)
            disp = h.display_name if h.display_name and h.display_name.lower() != col.lower().replace("_", " ") else ""
            attrs.append(Attribute(
                name=col, type=_declared_type(decl or "", h.logical_type), nullable=not nn and col.lower() not in pk_lower,
                primary_key=col.lower() in pk_lower, unique=col.lower() in unique[t],
                display_name=h.display_name, aliases=[a for a in dict.fromkeys(([disp] if disp else [])
                                                                                + short_aliases(t, col))]))
        # « the names of cartoons » sans colonne « name » : le nom affiché est la première colonne texte non clé
        if not any("name" in a.name.lower() for a in attrs):
            disp_col = next((a for a in attrs if a.type == "TEXT" and not a.primary_key
                             and not a.name.lower().endswith("id")), None)
            if disp_col is not None:
                disp_col.aliases.append("name")
        disp_t = hints.table_display.get(t.lower(), "")
        entities.append(Entity(name=t, attributes=attrs, display_name=disp_t,
                               aliases=[disp_t] if disp_t and disp_t.lower() != t.lower().replace("_", " ") else [],
                               position=_layout(len(tables), i)))

    rels: list[Relationship] = []
    seen = set()
    for (t, c, rt, rc) in fks:
        t, rt = lower_tables.get(t.lower(), t), lower_tables.get(rt.lower(), rt)
        if t not in info or rt not in info:
            continue
        col = next((r[1] for r in info[t] if r[1].lower() == c.lower()), None)
        if not rc:
            rc = pk_of[rt][0] if len(pk_of[rt]) == 1 else ""
        rcol = next((r[1] for r in info[rt] if r[1].lower() == rc.lower()), None)
        if col is None or rcol is None or (t, col, rt, rcol) in seen:
            continue
        seen.add((t, col, rt, rcol))
        one_to_one = (pk_of[t] == [col.lower()]) or col.lower() in unique[t]
        rels.append(Relationship(
            name=f"{t}.{col}->{rt}.{rcol}", source=t, source_attribute=col, target=rt, target_attribute=rcol,
            kind="one_to_one" if one_to_one else "many_to_one",
            source_cardinality="0..1" if one_to_one else "0..N",
            target_cardinality="1" if notnull.get((t.lower(), col.lower())) else "0..1"))
    return Schema(name=name, description=description, entities=entities, relationships=rels)
