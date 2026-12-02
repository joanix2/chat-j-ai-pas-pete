"""Spider (Yu et al., 2018) : plafond d'expressivité du moteur symbolique sur les SQL de référence.

Avant tout run de bout en bout, on mesure quelle part des requêtes gold de Spider dev la grammaire peut *exprimer*.
C'est une borne supérieure de l'exactitude d'exécution du système, quel que soit le modèle de décision : une requête
que la grammaire ne peut pas dériver ne sera jamais produite.

Niveaux cumulatifs (chacun inclut le précédent) :

- ``current``  : la grammaire `examples/relational_input.bnf` telle qu'elle est (SELECT * | 1-2 colonnes | un agrégat |
  GROUP BY une clé + un agrégat ; jointures sur clés étrangères ; WHERE de 1-2 comparaisons colonne/littéral) ;
- ``sort_limit`` : + ORDER BY (une expression) et LIMIT, déjà présents dans le plan relationnel et le compilateur ;
- ``flat``  : + projections libres (n colonnes / agrégats), COUNT(DISTINCT), HAVING, WHERE plus long, NOT, IN-liste :
  tout le SQL « plat » sans sous-requête ;
- ``nested`` : + sous-requêtes et opérations ensemblistes (UNION / INTERSECT / EXCEPT) = 100 %.

L'analyse est syntaxique (conditions nécessaires) : elle ne vérifie pas que la question fournit les valeurs ou que le
NLP relie les bons éléments. Le plafond `current` est donc optimiste.

Usage :  python -m app.benchmarks.spider --spider external_benchmarks/spider \
             --evaluator external_benchmarks/test-suite-sql-eval --out data/experiments/spider/coverage.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp

TIERS = ("current", "sort_limit", "flat", "nested")
_CMP = {exp.EQ: "=", exp.NEQ: "!=", exp.GT: ">", exp.GTE: ">=", exp.LT: "<", exp.LTE: "<=", exp.Like: "LIKE",
        exp.Between: "BETWEEN", exp.In: "IN"}
_AGG = (exp.Count, exp.Sum, exp.Avg, exp.Min, exp.Max)


@dataclass
class Features:
    parse_error: str = ""
    set_op: bool = False
    subquery: bool = False
    order_by: bool = False
    limit: bool = False
    having: bool = False
    group_keys: int = 0
    select_star: bool = False
    select_cols: int = 0
    select_aggs: int = 0
    select_other: int = 0          # arithmétique, littéraux…
    count_distinct: bool = False
    distinct: bool = False
    joins: int = 0
    joins_on_fk: bool = True
    where_atoms: int = 0
    where_ops: list[str] = field(default_factory=list)
    where_connectives: list[str] = field(default_factory=list)
    where_not: bool = False
    where_col_vs_col: bool = False
    group_key_selected: bool = True
    order_simple: bool = True
    blockers: list[str] = field(default_factory=list)


def _fk_pairs(table: dict[str, Any]) -> set[frozenset[tuple[str, str]]]:
    cols = table["column_names_original"]
    names = table["table_names_original"]
    out = set()
    for a, b in table["foreign_keys"]:
        ta, ca = names[cols[a][0]].lower(), cols[a][1].lower()
        tb, cb = names[cols[b][0]].lower(), cols[b][1].lower()
        out.add(frozenset({(ta, ca), (tb, cb)}))
    return out


def _resolve(col: exp.Column, aliases: dict[str, str]) -> tuple[str, str]:
    t = col.table.lower()
    return aliases.get(t, t), col.name.lower()


def analyze(sql: str, table: dict[str, Any]) -> Features:
    f = Features()
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception as e:  # noqa: BLE001 - on veut toute erreur de parse
        f.parse_error = str(e).splitlines()[0][:200]
        return f
    if isinstance(tree, (exp.Union, exp.Intersect, exp.Except)) or tree.find(exp.Union, exp.Intersect, exp.Except):
        f.set_op = True
    selects = list(tree.find_all(exp.Select))
    f.subquery = len(selects) > 1 and not f.set_op or (f.set_op and len(selects) > 2) or \
        any(isinstance(s.parent, (exp.Subquery, exp.In, exp.Paren)) for s in selects[1:] if not f.set_op)
    if f.set_op:
        f.subquery = f.subquery or any(s.find(exp.Subquery) or s.args.get("where") and s.args["where"].find(exp.Select)
                                       for s in selects)
    sel = tree if isinstance(tree, exp.Select) else selects[0]

    aliases: dict[str, str] = {}
    for t in sel.find_all(exp.Table):
        if t.alias:
            aliases[t.alias.lower()] = t.name.lower()
    single_table = None
    tables = [t.name.lower() for t in sel.find_all(exp.Table) if t.find_ancestor(exp.Select) is sel]
    if len(tables) == 1:
        single_table = tables[0]

    def res(c: exp.Column) -> tuple[str, str]:
        t, n = _resolve(c, aliases)
        return (t or (single_table or ""), n)

    f.order_by = sel.args.get("order") is not None
    if f.order_by:
        f.order_simple = len(sel.args["order"].expressions) == 1
    f.limit = sel.args.get("limit") is not None
    f.having = sel.args.get("having") is not None
    f.distinct = sel.args.get("distinct") is not None
    group = sel.args.get("group")
    keys = [res(k) for k in group.expressions if isinstance(k, exp.Column)] if group else []
    f.group_keys = len(group.expressions) if group else 0

    for e in sel.expressions:
        inner = e.this if isinstance(e, exp.Alias) else e
        if isinstance(inner, exp.Star):
            f.select_star = True
        elif isinstance(inner, exp.Column):
            if isinstance(inner.this, exp.Star):
                f.select_star = True
            else:
                f.select_cols += 1
                if keys and res(inner) not in keys:
                    f.group_key_selected = False
        elif isinstance(inner, _AGG):
            f.select_aggs += 1
            if isinstance(inner.this, exp.Distinct):
                f.count_distinct = True
        else:
            f.select_other += 1
    if keys and f.select_cols == 0:
        f.group_key_selected = False

    fks = _fk_pairs(table)
    for j in sel.args.get("joins") or []:
        f.joins += 1
        on = j.args.get("on")
        if on is None:
            f.joins_on_fk = False
            continue
        for eq in on.find_all(exp.EQ):
            if isinstance(eq.this, exp.Column) and isinstance(eq.expression, exp.Column):
                if frozenset({res(eq.this), res(eq.expression)}) not in fks:
                    f.joins_on_fk = False
            else:
                f.joins_on_fk = False

    where = sel.args.get("where")
    if where is not None:
        def walk(node: exp.Expression) -> None:
            if isinstance(node, exp.Paren):
                walk(node.this)
            elif isinstance(node, (exp.And, exp.Or)):
                f.where_connectives.append("AND" if isinstance(node, exp.And) else "OR")
                walk(node.this)
                walk(node.expression)
            elif isinstance(node, exp.Not):
                f.where_not = True
                walk(node.this)
            else:
                f.where_atoms += 1
                op = _CMP.get(type(node), type(node).__name__)
                f.where_ops.append(op)
                rhs = node.args.get("expression")
                # Spider écrit souvent les chaînes entre guillemets doubles ("France") : sqlglot les lit comme des
                # identifiants entre guillemets. Un identifiant quoté sans table à droite est donc un littéral.
                rhs_is_literal = isinstance(rhs, exp.Column) and not rhs.table and rhs.this.args.get("quoted")
                if isinstance(node.this, exp.Column) and isinstance(rhs, exp.Column) and not rhs_is_literal:
                    f.where_col_vs_col = True
        walk(where.this)
    return f


def tier(f: Features) -> str | None:
    """Premier niveau qui exprime la requête ; remplit `f.blockers` (ce qui manque au niveau `current`)."""
    b = f.blockers
    if f.parse_error:
        b.append("parse")
        return None
    if f.set_op:
        b.append("set_op")
    if f.subquery:
        b.append("subquery")
    if f.set_op or f.subquery:
        return "nested"
    flat_needed = []
    if f.having:
        flat_needed.append("having")
    if f.group_keys > 1:
        flat_needed.append("group_multi_key")
    if f.count_distinct:
        flat_needed.append("count_distinct")
    if f.select_other:
        flat_needed.append("select_expression")
    n_sel = f.select_cols + f.select_aggs
    if f.group_keys:
        if not (f.select_aggs == 1 and f.select_cols == 1 and f.group_key_selected) and \
                not (f.select_aggs == 0 and f.select_cols == 1 and f.group_key_selected):
            flat_needed.append("group_projection")
    else:
        if f.select_aggs and f.select_cols:
            flat_needed.append("mixed_col_agg_without_group")
        elif f.select_aggs > 1:
            flat_needed.append("multi_aggregate")
        elif f.select_cols > 2:
            flat_needed.append("more_than_2_columns")
        if f.select_star and n_sel:
            flat_needed.append("star_plus_columns")
    if f.distinct and f.select_aggs:
        flat_needed.append("distinct_with_aggregate")
    if not f.joins_on_fk:
        flat_needed.append("join_not_on_fk")
    if f.where_atoms > 2:
        flat_needed.append("where_more_than_2")
    if f.where_not:
        flat_needed.append("not")
    if f.where_col_vs_col:
        flat_needed.append("where_col_vs_col")
    if any(op not in {"=", "!=", ">", ">=", "<", "<=", "LIKE", "BETWEEN"} for op in f.where_ops):
        flat_needed.append("where_op:" + ",".join(sorted({op for op in f.where_ops if op not in
                                                          {"=", "!=", ">", ">=", "<", "<=", "LIKE", "BETWEEN"}})))
    if len(set(f.where_connectives)) > 1:
        flat_needed.append("and_or_mix")
    if f.order_by and not f.order_simple:
        flat_needed.append("order_multi")
    b.extend(flat_needed)
    if flat_needed:
        return "flat"
    if f.order_by or f.limit:
        b.extend(x for x, on in (("order_by", f.order_by), ("limit", f.limit)) if on)
        return "sort_limit"
    return "current"


def hardness_levels(gold: list[tuple[str, str]], spider_dir: Path, evaluator_dir: Path) -> list[str]:
    """Difficulté officielle (easy/medium/hard/extra) via `evaluation.Evaluator.eval_hardness`."""
    sys.path.insert(0, str(evaluator_dir))
    from evaluation import Evaluator  # type: ignore[import-not-found]
    from process_sql import Schema, get_schema, get_sql  # type: ignore[import-not-found]
    ev = Evaluator()
    out = []
    cache: dict[str, Any] = {}
    for sql, db in gold:
        if db not in cache:
            cache[db] = Schema(get_schema(str(spider_dir / "database" / db / f"{db}.sqlite")))
        out.append(ev.eval_hardness(get_sql(cache[db], sql)))
    return out


def run(spider_dir: Path, evaluator_dir: Path) -> dict[str, Any]:
    tables = {t["db_id"]: t for t in json.loads((spider_dir / "tables.json").read_text())}
    gold = [tuple(line.rsplit("\t", 1)) for line in (spider_dir / "dev_gold.sql").read_text().splitlines() if line]
    hard = hardness_levels(gold, spider_dir, evaluator_dir)
    rows = []
    for i, ((sql, db), h) in enumerate(zip(gold, hard)):
        f = analyze(sql, tables[db])
        t = tier(f)
        rows.append({"index": i, "db_id": db, "hardness": h, "tier": t, "sql": sql, **asdict(f)})

    levels = ("easy", "medium", "hard", "extra", "all")
    table: dict[str, dict[str, Any]] = {}
    for lv in levels:
        sub = [r for r in rows if lv == "all" or r["hardness"] == lv]
        cum, acc = {}, 0
        by_tier = Counter(r["tier"] for r in sub)
        for t in TIERS:
            acc += by_tier.get(t, 0)
            cum[t] = {"count": acc, "share": round(acc / len(sub), 4)}
        table[lv] = {"n": len(sub), "cumulative": cum, "parse_errors": by_tier.get(None, 0)}
    blockers = Counter(b for r in rows if r["tier"] != "current" for b in r["blockers"])
    only = Counter(r["blockers"][0] for r in rows if len(r["blockers"]) == 1)
    per_db = defaultdict(lambda: Counter())
    for r in rows:
        per_db[r["db_id"]][r["tier"]] += 1
    return {"dataset": "Spider 1.0 dev", "n": len(rows), "coverage": table,
            "blockers": dict(blockers.most_common()), "single_blocker": dict(only.most_common()),
            "per_db_current": {d: c["current"] for d, c in sorted(per_db.items())}, "rows": rows}


def _print(report: dict[str, Any]) -> None:
    print(f"{report['dataset']} — {report['n']} requêtes gold\n")
    print(f"{'niveau':<8}{'n':>6}" + "".join(f"{t:>14}" for t in TIERS))
    for lv, d in report["coverage"].items():
        cells = "".join(f"{d['cumulative'][t]['count']:>6} ({d['cumulative'][t]['share']*100:4.1f}%)" for t in TIERS)
        print(f"{lv:<8}{d['n']:>6}{cells}")
    print("\nBloqueurs (requêtes hors niveau `current`, plusieurs possibles par requête) :")
    for k, v in list(report["blockers"].items())[:20]:
        print(f"  {k:<34}{v:>5}")
    print("\nRequêtes bloquées par un seul élément :")
    for k, v in list(report["single_blocker"].items())[:12]:
        print(f"  {k:<34}{v:>5}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--spider", type=Path, default=Path("external_benchmarks/spider"))
    ap.add_argument("--evaluator", type=Path, default=Path("external_benchmarks/test-suite-sql-eval"))
    ap.add_argument("--out", type=Path, default=Path("data/experiments/spider/coverage.json"))
    a = ap.parse_args(argv)
    report = run(a.spider.resolve(), a.evaluator.resolve())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    _print(report)
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
