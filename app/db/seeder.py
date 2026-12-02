"""Peuplement reproductible avec Faker, respectant clés primaires, unicité et clés étrangères."""
from __future__ import annotations

import random
from typing import Any, Mapping

import networkx as nx
from faker import Faker
from sqlalchemy import func, insert, select

from ..schema.model import Schema
from .experimental import ExperimentalDatabase

CHOICES: dict[str, list[str]] = {
    "status": ["pending", "paid", "shipped", "delivered", "cancelled"],
    "category": ["books", "electronics", "garden", "toys", "clothing", "food"],
    "city": ["Paris", "Lyon", "Marseille", "Toulouse", "Nantes", "Lille", "Bordeaux"],
    "country": ["France", "Belgique", "Suisse", "Canada"],
}


def _make_value(fk: Faker, rng: random.Random, table: str, attr, index: int) -> Any:
    name = attr.name.lower()
    if name in CHOICES and attr.type == "TEXT":
        return rng.choice(CHOICES[name])
    t = attr.type
    if t == "INTEGER":
        if name in ("age",):
            return rng.randint(18, 85)
        if name in ("quantity", "qty"):
            return rng.randint(1, 10)
        return rng.randint(0, 1000)
    if t == "FLOAT":
        return round(rng.uniform(1, 500), 2)
    if t == "BOOLEAN":
        return rng.random() < 0.7
    if t == "DATE":
        return fk.date_between(start_date="-3y", end_date="today")
    if t == "DATETIME":
        return fk.date_time_between(start_date="-3y", end_date="now").replace(microsecond=0)
    if "mail" in name:
        return fk.email()
    if name in ("name", "title", "label"):
        if "product" in table.lower() or "item" in table.lower():
            return fk.word().capitalize() + " " + fk.word()
        return fk.name()
    if "phone" in name:
        return fk.phone_number()
    if "address" in name:
        return fk.street_address()
    return fk.word()


def seed_database(db: ExperimentalDatabase, schema: Schema, counts: Mapping[str, int] | int = 20,
                  seed: int = 0, clear: bool = False) -> dict[str, int]:
    """Insère des lignes synthétiques ; mêmes entrées (schéma, effectifs, graine) => mêmes données.

    Les tables sont traitées des parents vers les enfants. Les clés étrangères pointent vers des lignes
    existantes ; les colonnes `unique` reçoivent des valeurs distinctes (suffixe en cas de collision).
    """
    fk = Faker("fr_FR")
    Faker.seed(seed)
    fk.seed_instance(seed)
    rng = random.Random(seed)
    graph = nx.DiGraph()
    graph.add_nodes_from(e.name for e in schema.entities)
    for r in schema.relationships:
        if r.source != r.target:
            graph.add_edge(r.target, r.source)
    try:
        order = list(nx.topological_sort(graph))
    except nx.NetworkXUnfeasible:
        order = [e.name for e in schema.entities]
    if clear:
        db.clear()
    md = db.reflect()
    inserted: dict[str, int] = {}
    parents: dict[tuple[str, str], list[Any]] = {}
    with db.engine.begin() as conn:
        for tname in order:
            entity = schema.entity(tname)
            if entity is None or tname not in md.tables:
                continue
            n = counts if isinstance(counts, int) else int(counts.get(tname, 20))
            table = md.tables[tname]
            fks = {r.source_attribute: r for r in schema.relationships if r.source == tname}
            rows, used = [], {a.name: set() for a in entity.attributes}
            single_int_pk = len(entity.primary_key) == 1 and entity.primary_key[0].type == "INTEGER"
            start = (conn.execute(select(func.max(table.c[entity.primary_key[0].name]))).scalar() or 0
                     if single_int_pk else 0)
            for i in range(n):
                row: dict[str, Any] = {}
                for a in entity.attributes:
                    if a.primary_key and single_int_pk:
                        row[a.name] = start + i + 1
                        continue
                    if a.name in fks:
                        rel = fks[a.name]
                        key = (rel.target, rel.target_attribute)
                        if key not in parents:
                            tt = md.tables[rel.target]
                            parents[key] = [r[0] for r in conn.execute(select(tt.c[rel.target_attribute]).order_by(
                                tt.c[rel.target_attribute]))]
                        pool = parents[key]
                        if not pool:
                            if a.nullable:
                                row[a.name] = None
                                continue
                            raise ValueError(f"impossible de peupler {tname}.{a.name} : « {rel.target} » est vide")
                        row[a.name] = rng.choice(pool)
                        continue
                    if a.nullable and not a.primary_key and not a.unique and rng.random() < 0.05:
                        row[a.name] = None
                        continue
                    v = _make_value(fk, rng, tname, a, i)
                    if a.unique or a.primary_key:
                        base, k = v, 1
                        while v in used[a.name]:
                            v = f"{base}{k}" if isinstance(base, str) else base + k
                            k += 1
                    used[a.name].add(v)
                    row[a.name] = v
                rows.append(row)
            if rows:
                conn.execute(insert(table), rows)
            inserted[tname] = len(rows)
    return inserted
