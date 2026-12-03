"""Entraînement du modèle de décision « lecteur gelé » (voir `reader.py`), **sans modèle enseignant**.

    python -m app.core.decision.reader_train [--synthetic 150] [--out data/models/liquid_reader.pt]

Étiquettes : pour chaque question, l'oracle (`oracle.py`) explore toutes les dérivations de la grammaire et marque,
à chaque décision, les actions qui mènent encore au programme attendu. Programmes attendus :
- corpus `neurosymbolic_benchmark/` (s'il est présent) : AST de référence de chaque question ;
- questions synthétiques (`QuestionFactory`) : AST (ou valeur) construit avec la question.

Domaines (disjoints) :
- entraînement : domaines `train` du corpus + schéma d'exemple `library` ;
- calibration (température, seuil conforme, seuil hors domaine) : domaine `validation` du corpus ; sans corpus,
  une part des questions `library` mise de côté ;
- jamais lus ici : domaines `test` du corpus et schéma `ecommerce` de l'espace de travail (questions libres).
20 % des groupes de questions d'entraînement servent à l'arrêt anticipé. Les groupes de calibration sont
eux-mêmes séparés entre ajustement de température et estimation du quantile.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import tempfile
import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from ...config import settings
from .oracle import BudgetExceeded, label_question
from .questions import QuestionFactory
from .backbones import READERS, reader_spec
from .reader import (ALPHA, Calibration, FrozenReader, ReaderBundle, ReaderHead,
                     StepFeatures, checkpoint_path, conformal_qhat, fit_temperature, option_text, question_text)

# -- exemples ----------------------------------------------------------------------------------------------------
def corpus_examples(evaluator: Any, split: str, tmp: Path, envs: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for ex in evaluator.corpus.examples(split):
        env = evaluator._env(ex["schema_id"], tmp, envs)
        out.append({"question": ex["question"], "env": env, "ref": date.fromisoformat(ex["reference_date"]),
                    "gold": ex["ast"], "value": None, "grammar": "relational_input", "group": ex["group_id"],
                    "source": "corpus"})
    return out


def synthetic_examples(env: Any, n: int, seed: int, ref: date) -> list[dict[str, Any]]:
    """Questions synthétiques sur le schéma de `env` ; valeurs d'exemple complétées depuis la base si besoin."""
    for e in env.schema.entities:
        for a in e.attributes:
            vals = (env.values or {}).get(f"{e.name}.{a.name}") or []
            if vals and not a.examples:
                a.examples = [v for v in vals if isinstance(v, str) and 2 <= len(v) <= 30][:6]
    return [{"question": q.text, "env": env, "ref": ref, "gold": q.gold, "value": q.value, "grammar": q.grammar,
             "group": f"{env.schema.name}.{q.template}", "template": q.template, "source": "synthétique"}
            for q in QuestionFactory(env.schema, seed, ref).sample(n, typos=0.15)]


def library_env() -> Any:
    from ...core.pipeline import Environment
    from ...schema.examples import library_schema
    from .dataset import schema_values

    schema = library_schema()
    return Environment(schema=schema, values=schema_values(schema))


def collect(nlp: Any, examples: list[dict[str, Any]], grammars: dict[str, str], budget: int,
            ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Exemples -> décisions étiquetées par l'oracle (ensembles d'actions correctes)."""
    out = []
    stats: dict[str, Any] = {"questions": len(examples), "labelled": 0, "not_reachable": 0, "budget": 0,
                             "decisions": 0, "by_source": collections.Counter(),
                             "rejected_templates": collections.Counter()}
    started = time.perf_counter()
    for index, ex in enumerate(examples):
        if index % 25 == 0:
            print(f"oracle : {index}/{len(examples)} questions, {stats['labelled']} étiquetées, "
                  f"{stats['budget']} hors budget ({time.perf_counter() - started:.1f} s)", flush=True)
        env = ex["env"]
        try:
            ctx, res = label_question(nlp, ex["question"], env.schema, env.values, ex["ref"], grammars[ex["grammar"]],
                                      gold=ex["gold"], value=ex["value"], max_depth=settings.max_depth,
                                      max_nodes=settings.max_nodes, budget=budget, database=env.database)
        except BudgetExceeded:
            stats["budget"] += 1
            continue
        if not res.found:
            stats["not_reachable"] += 1
            stats["rejected_templates"][ex.get("template") or ex["group"].split(".", 1)[-1]] += 1
            continue
        feat = StepFeatures(ctx)
        steps = [{"texts": [option_text(s.state, a) for a in s.actions], "sym": feat(s.state, s.actions),
                  "good": s.good} for s in res.decisions()]
        stats["labelled"] += 1
        stats["decisions"] += len(steps)
        stats["by_source"][ex["source"]] += 1
        out.append({"group": ex["group"], "source": ex["source"], "question": question_text(ctx), "steps": steps})
    stats["by_source"] = dict(stats["by_source"])
    stats["rejected_templates"] = dict(stats["rejected_templates"])
    return out, stats


def spider_examples(split: str, n: int, seed: int,
                    tiers: tuple[str, ...] = ("current", "sort_limit", "flat")) -> list[dict[str, Any]]:
    """Questions officielles de Spider (`train` : 140 bases, aucune en commun avec `dev`). Échantillon déterministe ;
    groupe = base, pour que les partitions d'ajustement, de validation et de calibration soient des bases disjointes."""
    from ...benchmarks.datasets import get_dataset

    rows = [e for e in get_dataset("spider").examples(split) if e.coverage_tier in tiers]
    random.Random(seed).shuffle(rows)
    rows = rows[:n] if n else rows
    return [{"question": e.question, "db_id": e.db_id, "gold_sql": e.gold_sql, "language": e.language,
             "group": f"spider.{e.db_id}", "source": "spider", "grammar": "relational_input"} for e in rows]


def collect_spider(examples: list[dict[str, Any]], grammar_text: str, budget: int
                   ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Étiquettes par **dénotation** (oracle du benchmark, `benchmarks/reference.py`) : une action est bonne si une
    dérivation sous elle renvoie le même résultat que le SQL gold sur la base. Aucun AST de référence n'est requis,
    aucun modèle enseignant. Analyse identique à celle du runner de benchmark."""
    from ...benchmarks import reference as REF
    from ...benchmarks.runner import RunConfig, Runner
    from ...core.pipeline import _compiled
    from .liquidnet import option_key, question_links
    from ..nlp.models import NLPConfig

    runner = Runner(RunConfig.from_dict({"engine": "heuristic", "official_report": False}))
    grammar = _compiled(grammar_text).require_ok()
    out: list[dict[str, Any]] = []
    stats: dict[str, Any] = {"questions": len(examples), "labelled": 0, "not_reachable": 0, "budget": 0,
                             "gold_error": 0, "decisions": 0, "by_source": collections.Counter(),
                             "rejected_templates": collections.Counter()}
    started = time.perf_counter()
    by_db: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for ex in examples:
        by_db[ex["db_id"]].append(ex)
    done = 0
    for db_id in sorted(by_db):
        with tempfile.TemporaryDirectory(prefix="gp-spider-") as tmp:  # une copie de base à la fois (disque)
            envs: dict[str, Any] = {}
            env = runner._env(db_id, Path(tmp), envs)
            try:
                for ex in by_db[db_id]:
                    done += 1
                    if done % 50 == 0:
                        print(f"oracle spider : {done}/{len(examples)}, {stats['labelled']} étiquetées, "
                              f"{stats['not_reachable']} non atteignables, {stats['budget']} hors budget "
                              f"({time.perf_counter() - started:.0f} s)", flush=True)
                    ctx = runner.qp.analyze(ex["question"], env, NLPConfig(language=ex["language"])).context
                    status, res = REF.reference(ctx, env.schema, env.database, grammar, ex["gold_sql"], env.db_path,
                                                settings.max_depth, settings.max_nodes, budget)
                    if status != "reachable":
                        stats[{"unreachable": "not_reachable"}.get(status, status)] += 1
                        continue
                    feat = StepFeatures(ctx)
                    steps = [{"texts": [option_text(s.state, a) for a in s.actions],
                              "keys": [option_key(s.state, a) for a in s.actions],
                              "sym": feat(s.state, s.actions), "good": s.good} for s in res.decisions()]
                    stats["labelled"] += 1
                    stats["decisions"] += len(steps)
                    stats["by_source"]["spider"] += 1
                    # `db_id` et liens de la question : entrées du réseau liquide conditionné par le schéma
                    out.append({"group": ex["group"], "source": "spider", "question": question_text(ctx),
                                "db_id": db_id, "links": question_links(ctx), "steps": steps})
            finally:
                env.database.dispose()
    stats["by_source"] = dict(stats["by_source"])
    stats["rejected_templates"] = dict(stats["rejected_templates"])
    return out, stats


# -- tenseurs ------------------------------------------------------------------------------------------------------
def question_key(item: dict[str, Any]) -> str:
    return " ".join(item["question"].casefold().split())


def split_groups(items: list[dict[str, Any]], rng: random.Random, fraction: float,
                 purpose: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Sépare des familles entières ; les familles partageant une question restent dans le même split."""
    groups = sorted({it["group"] for it in items})
    parent = {g: g for g in groups}

    def root(g: str) -> str:
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    seen: dict[str, str] = {}
    for it in items:
        key, group = question_key(it), it["group"]
        if key in seen:
            a, b = sorted((root(group), root(seen[key])))
            parent[b] = a
        else:
            seen[key] = group
    components = sorted({root(g) for g in groups})
    if len(components) < 2:
        raise ValueError(f"{purpose} : au moins deux groupes de questions sont nécessaires")
    rng.shuffle(components)
    held = set(components[:max(1, min(len(components) - 1, int(len(components) * fraction)))])
    return ([it for it in items if root(it["group"]) not in held],
            [it for it in items if root(it["group"]) in held])


def fit_center(reader: FrozenReader, items: list[dict[str, Any]]) -> np.ndarray:
    """Le centrage est appris exclusivement sur les questions et options du jeu d'ajustement."""
    texts = sorted({t for it in items for s in it["steps"] for t in s["texts"]})
    vectors = [reader.tokens(it["question"]) for it in items]
    if texts:
        vectors.append(reader.pooled(texts))
    return np.concatenate(vectors).mean(0)


class Encoded:
    """Décisions d'un ensemble de questions (questions et options lues une fois par l'encodeur gelé)."""

    def __init__(self, items: list[dict[str, Any]], reader: FrozenReader, ablate: bool = False):
        import torch

        self.rows = [(qi, s) for qi, it in enumerate(items) for s in it["steps"]]
        self.q = [torch.from_numpy(reader.tokens(it["question"])) for it in items]
        self.reader = reader
        self.ablate = ablate  # ablation : lecteur remplacé par des zéros (mesure de ce qu'apporte l'encodeur)

    def batch(self, idx: list[int]):
        import torch

        rows = [self.rows[i] for i in idx]
        L = max(len(self.q[qi]) for qi, _ in rows)
        N = max(len(s["texts"]) for _, s in rows)
        H = self.q[0].shape[1]
        qtok = torch.zeros(len(rows), L, H)
        qmask = torch.zeros(len(rows), L, dtype=torch.bool)
        opt = torch.zeros(len(rows), N, H)
        sym = torch.zeros(len(rows), N, rows[0][1]["sym"].shape[1])
        omask = torch.zeros(len(rows), N, dtype=torch.bool)
        good = torch.zeros(len(rows), N, dtype=torch.bool)
        for b, (qi, s) in enumerate(rows):
            q = self.q[qi]
            qtok[b, : len(q)] = q
            qmask[b, : len(q)] = True
            n = len(s["texts"])
            opt[b, :n] = torch.from_numpy(self.reader.pooled(s["texts"]))
            sym[b, :n] = torch.from_numpy(s["sym"])
            omask[b, :n] = True
            good[b, s["good"]] = True
        if self.ablate:
            qtok.zero_()
            opt.zero_()
        return qtok, qmask, opt, sym, omask, good


def set_loss(logits: Any, good: Any) -> Any:
    """-log P(une action correcte) = logsumexp(toutes) - logsumexp(bonnes)."""
    import torch

    return (torch.logsumexp(logits, -1) - torch.logsumexp(logits.masked_fill(~good, float("-inf")), -1)).mean()


def logits_of(head: Any, data: Encoded) -> list[np.ndarray]:
    import torch

    head.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(data.rows), 128):
            idx = list(range(i, min(i + 128, len(data.rows))))
            z = head(*data.batch(idx)[:5])
            for b, j in enumerate(idx):
                out.append(z[b, : len(data.rows[j][1]["texts"])].numpy().astype(np.float64))
    return out


def softmax(z: np.ndarray, t: float = 1.0) -> np.ndarray:
    e = np.exp((z - z.max()) / t)
    return e / e.sum()


def ece(probs: list[np.ndarray], goods: list[list[int]], bins: int = 10) -> float:
    conf = np.array([p.max() for p in probs])
    hit = np.array([int(int(np.argmax(p)) in g) for p, g in zip(probs, goods)])
    total = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            total += m.mean() * abs(conf[m].mean() - hit[m].mean())
    return float(total)


def _corpus_items(args: argparse.Namespace, corpus: Any, lib: Any, grammars: dict[str, str], rng: random.Random,
                  reference_date: date) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Corpus interne (`train` / `validation`) et questions synthétiques, étiquetés par égalité d'AST."""
    from ...benchmarks.evaluate import CorpusEvaluator
    from ...services import example_grammar, pipeline

    with tempfile.TemporaryDirectory(prefix="gp-reader-") as tmp:
        envs: dict[str, Any] = {}
        try:
            train_ex = synthetic_examples(lib, args.synthetic, args.seed, reference_date)
            cal_ex: list[dict[str, Any]] = []
            if corpus.available and not args.no_corpus:
                evaluator = CorpusEvaluator(corpus, pipeline(), example_grammar)
                train_ex += corpus_examples(evaluator, "train", Path(tmp), envs)
                cal_ex += corpus_examples(evaluator, "validation", Path(tmp), envs)
                for split, target, k in (("train", train_ex, 0), ("validation", cal_ex, 100)):
                    rows = corpus.examples(split)
                    for i, sid in enumerate(sorted({ex["schema_id"] for ex in rows})):
                        ref = date.fromisoformat(next(ex["reference_date"] for ex in rows if ex["schema_id"] == sid))
                        target += synthetic_examples(envs[sid], args.synthetic, args.seed + k + i + 1, ref)
            else:  # sans corpus : une part de `library` sert à la calibration
                train_ex, cal_ex = split_groups(train_ex, rng, 0.25, "calibration")
            nlp = pipeline()
            train_items, train_stats = collect(nlp, train_ex, grammars, args.budget)
            cal_items, cal_stats = collect(nlp, cal_ex, grammars, args.budget)
        finally:
            for env in envs.values():
                env.database.dispose()
    return train_items, train_stats, cal_items, cal_stats


# -- entraînement -----------------------------------------------------------------------------------------------
def train(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    from ...benchmarks.corpus import Corpus
    from ...services import example_grammar

    if not 0 < args.alpha < 1:
        raise ValueError("alpha doit être dans ]0, 1[")
    if (min(args.epochs, args.patience, args.batch, args.dim, args.budget) < 1
            or args.lr <= 0 or args.max_length < 2 or args.synthetic < 0):
        raise ValueError("hyperparamètres d'entraînement invalides")
    reference_date = date.fromisoformat(args.reference_date)
    spec = reader_spec(args.reader, args.revision, args.backend)
    profile = next((name for name, s in READERS.items() if s.model == spec.model), None)
    if not args.out and profile is None:
        raise ValueError("un lecteur personnalisé nécessite --out (chemin du checkpoint)")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    grammars = {g: example_grammar(g) for g in ("relational_input", "arithmetic_input")}
    t0 = time.perf_counter()
    corpus = Corpus(settings.benchmark_dir)
    lib = library_env()
    spider = int(getattr(args, "spider", 0) or 0)
    if spider:
        # Spider train seul : bases disjointes de Spider dev ; 20 % des bases (tirées au hasard) pour la calibration
        cache = Path(args.items_cache) if getattr(args, "items_cache", None) else None
        if cache is not None and cache.is_file():  # décisions étiquetées réutilisées (même oracle, autre lecteur)
            import pickle
            items, stats = pickle.loads(cache.read_bytes())
            print(f"décisions étiquetées relues : {cache}")
        else:
            items, stats = collect_spider(spider_examples("train", spider, args.seed),
                                          grammars["relational_input"], args.budget)
            if cache is not None:
                import pickle
                cache.write_bytes(pickle.dumps((items, stats)))
        train_items, cal_items = split_groups(items, rng, 0.2, "calibration")
        train_stats = {**stats, "questions": len(train_items)}
        cal_stats = {"questions": len(cal_items), "source": "spider train (bases mises de côté)"}
        print(f"oracle spider : {json.dumps(stats, ensure_ascii=False)} ({time.perf_counter() - t0:.1f} s)")
    else:
        train_items, train_stats, cal_items, cal_stats = _corpus_items(args, corpus, lib, grammars, rng,
                                                                       reference_date)
    print(f"oracle : train {json.dumps(train_stats, ensure_ascii=False)}\n"
          f"         calibration {json.dumps(cal_stats, ensure_ascii=False)} ({time.perf_counter() - t0:.1f} s)")

    # Les domaines ont parfois le même vocabulaire (« lieux »). Préserver le jeu de calibration
    # externe et retirer les doublons textuels du seul jeu d'entraînement, sans consulter le test.
    calibration_questions = {question_key(it) for it in cal_items}
    clean_train = [it for it in train_items if question_key(it) not in calibration_questions]
    train_stats["excluded_calibration_duplicates"] = len(train_items) - len(clean_train)
    train_items = clean_train
    print(f"séparation : {train_stats['excluded_calibration_duplicates']} doublons de calibration retirés "
          "de l'entraînement", flush=True)
    # Les quatre partitions restent disjointes par famille, même sans corpus externe.
    fit_items, dev_items = split_groups(train_items, rng, 0.2, "validation")
    temperature_items, cal_items = split_groups(cal_items, rng, 0.5, "température / quantile")
    partitions = {"fit": fit_items, "dev": dev_items, "temperature": temperature_items, "conformal": cal_items}
    for name, items in partitions.items():
        if not any(it["steps"] for it in items):
            raise ValueError(f"partition {name} sans décision étiquetée ; augmenter les données ou le budget oracle")
    names = list(partitions)
    for i, name in enumerate(names):
        for other in names[i + 1:]:
            if ({it["group"] for it in partitions[name]} & {it["group"] for it in partitions[other]}
                    or {question_key(it) for it in partitions[name]} & {question_key(it) for it in partitions[other]}):
                raise ValueError(f"fuite de données entre {name} et {other} (groupe ou question en commun)")

    reader = FrozenReader(spec.model, spec.revision, allow_download=args.allow_download,
                          backend=spec.backend, max_length=args.max_length)
    t1 = time.perf_counter()
    all_items = [it for items in partitions.values() for it in items]
    texts = sorted({t for it in all_items for s in it["steps"] for t in s["texts"]})
    reader.pooled(texts)
    for it in all_items:
        reader.tokens(it["question"])
    print(f"lecture gelée : {len(texts)} options, {len(all_items)} questions "
          f"({time.perf_counter() - t1:.1f} s)")

    fit = Encoded(fit_items, reader, args.ablate_reader)
    dev = Encoded(dev_items, reader, args.ablate_reader)
    temperature_data = Encoded(temperature_items, reader, args.ablate_reader)
    cal = Encoded(cal_items, reader, args.ablate_reader)

    head = ReaderHead(reader.dim, args.dim)
    head.mu.copy_(torch.from_numpy(fit_center(reader, fit_items)))
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-3)
    best, best_state, bad, history = -1.0, None, 0, []
    order = list(range(len(fit.rows)))
    for epoch in range(1, args.epochs + 1):
        head.train()
        rng.shuffle(order)
        total = 0.0
        for i in range(0, len(order), args.batch):
            qtok, qmask, o, sym, omask, good = fit.batch(order[i:i + args.batch])
            loss = set_loss(head(qtok, qmask, o, sym, omask), good)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(good)
        z = logits_of(head, dev)
        acc = float(np.mean([int(int(np.argmax(l)) in s["good"]) for l, (_, s) in zip(z, dev.rows)])) if dev.rows else 0.0
        history.append({"epoch": epoch, "loss": round(total / max(len(order), 1), 4), "dev_choice_accuracy": round(acc, 4)})
        print(f"époque {epoch}/{args.epochs} : loss={history[-1]['loss']:.4f}, validation={acc:.4f}", flush=True)
        if acc > best + 1e-9:
            best, bad = acc, 0
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    head.load_state_dict(best_state)
    head.eval()
    print(f"meilleure exactitude de choix (groupes mis de côté) : {best:.4f} ; époques : {len(history)}")

    # calibration : l'étiquette est un ensemble ; non-conformité = 1 - max p(action correcte)
    z = logits_of(head, cal)
    goods = [s["good"] for _, s in cal.rows]
    T = fit_temperature(logits_of(head, temperature_data), [s["good"] for _, s in temperature_data.rows])
    raw = [softmax(l) for l in z]
    probs = [softmax(l, T) for l in z]
    qhat = conformal_qhat([max(p[i] for i in g) for p, g in zip(probs, goods)], args.alpha)
    calib = Calibration(temperature=T, qhat=qhat, alpha=args.alpha, n=len(goods))
    sets = [calib.prediction_set(p) for p in probs]
    mu = head.mu.numpy()

    def unit(v: np.ndarray) -> np.ndarray:
        v = v - mu
        return v / max(float(np.linalg.norm(v)), 1e-9)

    train_q = np.stack([unit(reader.pooled([it["question"]])[0]) for it in fit_items])
    sims = [float((train_q @ unit(reader.pooled([it["question"]])[0])).max()) for it in cal_items]
    calib.ood_threshold = float(np.quantile(sims, 0.05)) if sims else -1.0
    calib.metrics = {
        "calibration_decisions": len(goods),
        "choice_accuracy": round(float(np.mean([int(int(np.argmax(p)) in g) for p, g in zip(probs, goods)])), 4),
        "ece_before": round(ece(raw, goods), 4), "ece_after": round(ece(probs, goods), 4),
        "set_coverage": round(float(np.mean([bool(set(s) & set(g)) for s, g in zip(sets, goods)])), 4),
        "mean_set_size": round(float(np.mean([len(s) for s in sets])), 3),
        "singleton_rate": round(float(np.mean([len(s) == 1 for s in sets])), 4),
        "empty_set_rate": round(float(np.mean([len(s) == 0 for s in sets])), 4),
        "ood_similarity_quantile_05": round(calib.ood_threshold, 4)}
    print("calibration :", json.dumps({"temperature": round(T, 3), "qhat": round(qhat, 4), **calib.metrics}))

    meta = {"trained_at": time.strftime("%Y-%m-%d %H:%M"), "train": train_stats, "calibration": cal_stats,
            "dev_choice_accuracy": round(best, 4), "history": history,
            "params_head": sum(p.numel() for p in head.parameters()), "reader": reader.name,
            "revision": reader.revision, "backend": reader.backend, "max_length": reader.max_length,
            "reference_date": args.reference_date,
            "partitions": {name: {"questions": len(items), "groups": sorted({it["group"] for it in items}),
                                   "decisions": sum(len(it["steps"]) for it in items)}
                           for name, items in partitions.items()},
            "dim": args.dim, "seed": args.seed, "ablate_reader": args.ablate_reader,
            "labels": ("oracle : dérivations dont le résultat d'exécution égale celui du SQL gold de Spider train "
                       f"({spider} questions tirées)" if spider else
                       "oracle : dérivations dont l'AST égale le programme attendu") + " (aucun modèle enseignant)"}
    bundle = ReaderBundle(head, calib, reader.name, reader.revision, train_q.astype(np.float32), meta,
                          reader.backend, reader.max_length)
    out = Path(args.out) if args.out else checkpoint_path(profile)
    bundle.save(out)
    print(f"enregistré : {out} ({out.stat().st_size / 1e6:.2f} Mo, tête {meta['params_head']} paramètres)")
    return {"meta": meta, "calibration": calib.__dict__}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reader", default="liquid", help="liquid, camembert, dépôt HF ou chemin local")
    ap.add_argument("--revision", default=None, help="révision du lecteur (celle du profil si omise)")
    ap.add_argument("--backend", choices=("auto", "lfm2"), default=None)
    ap.add_argument("--max-length", type=int, default=128)
    ap.add_argument("--allow-download", action="store_true", help="autoriser le téléchargement du lecteur")
    ap.add_argument("--reference-date", default=settings.reference_date().isoformat())
    ap.add_argument("--dim", type=int, default=96)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=5000, help="dérivations complètes explorées au plus par question")
    ap.add_argument("--synthetic", type=int, default=150, help="questions synthétiques par domaine")
    ap.add_argument("--no-corpus", action="store_true", help="n'utilise pas le corpus même s'il est présent")
    ap.add_argument("--items-cache", default=None, help="avec --spider : fichier des décisions étiquetées (réutilisé)")
    ap.add_argument("--spider", type=int, default=0,
                    help="N questions de Spider train étiquetées par dénotation (remplace corpus et synthétiques)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ablate-reader", action="store_true", help="ablation : sans l'encodeur (zéros à sa place)")
    train(ap.parse_args())


if __name__ == "__main__":
    main()
