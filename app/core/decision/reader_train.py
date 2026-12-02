"""Entraînement du modèle de décision « lecteur Liquid » (voir `reader.py`).

    python -m app.core.decision.reader_train [--epochs 80] [--out data/models/liquid_reader.pt]

Protocole (corpus `neurosymbolic_benchmark/`, domaines disjoints entre splits) :
- `train`      : trajectoires de l'heuristique gardées **seulement si le résultat exécuté est exact** ; 20 % des groupes
                 de questions sont mis de côté pour l'arrêt anticipé ;
- `validation` : calibration uniquement (température, seuil conforme, seuil hors domaine) ;
- `test`       : jamais lu ici (évaluation par `app.benchmarks`, modèle `liquid`).
"""
from __future__ import annotations

import argparse
import json
import random
import tempfile
import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from ...benchmarks.corpus import Corpus
from ...benchmarks.evaluate import CorpusEvaluator, rows_equal
from ...config import settings
from ...core.pipeline import PipelineOptions, _compiled
from ..nlp.models import NLPConfig
from ..providers.registry import Context
from ..transition import TransitionEngine
from .questions import QuestionFactory
from .reader import (ALPHA, DEFAULT_MODEL, DEFAULT_REVISION, Calibration, LiquidReader, ReaderBundle, ReaderHead,
                     StepFeatures, checkpoint_path, conformal_qhat, fit_temperature, option_text, question_text)


def gold_examples(evaluator: CorpusEvaluator, split: str) -> list[dict[str, Any]]:
    """Exemples du corpus : étiquette **or** (le résultat exécuté doit égaler les lignes attendues)."""
    return [{"question": ex["question"], "schema_id": ex["schema_id"], "reference_date": ex["reference_date"],
             "group": ex["group_id"], "expected_rows": ex["expected_rows"], "label": "gold"}
            for ex in evaluator.corpus.examples(split)]


def silver_examples(evaluator: CorpusEvaluator, split: str, n: int, tmp: Path, envs: dict[str, Any],
                    seed: int) -> list[dict[str, Any]]:
    """Questions synthétiques (`QuestionFactory`) sur les **domaines du split** : étiquette **argent** (l'heuristique doit
    répondre « fiable » avec un résultat non vide ; aucune comparaison à une vérité terrain)."""
    out = []
    for schema_id in sorted({ex["schema_id"] for ex in evaluator.corpus.examples(split)}):
        env = evaluator._env(schema_id, tmp, envs)
        for e in env.schema.entities:  # valeurs d'exemple tirées de la base (le corpus n'en fournit pas)
            for a in e.attributes:
                vals = env.values.get(f"{e.name}.{a.name}") or []
                if vals and not a.examples:
                    a.examples = [v for v in vals if isinstance(v, str) and 2 <= len(v) <= 30][:6]
        ref = next(ex["reference_date"] for ex in evaluator.corpus.examples(split) if ex["schema_id"] == schema_id)
        for q in QuestionFactory(env.schema, seed).sample(n, typos=0.15):
            out.append({"question": q.text, "schema_id": schema_id, "reference_date": ref,
                        "group": f"{schema_id}.{q.template}", "expected_rows": None, "label": "silver"})
    return out


def collect(evaluator: CorpusEvaluator, examples: list[dict[str, Any]], grammars: list[tuple[str, str]], tmp: Path,
            envs: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Questions -> étapes de décision de la trajectoire enseignante, gardée seulement si elle est vérifiée."""
    out, stats = [], {"questions": 0, "verified_gold": 0, "accepted_silver": 0, "steps": 0, "choice_steps": 0}
    for ex in examples:
        stats["questions"] += 1
        env = evaluator._env(ex["schema_id"], tmp, envs)
        nlp = NLPConfig(reference_date=date.fromisoformat(ex["reference_date"]), timezone="Europe/Paris")
        opts = PipelineOptions(model="heuristic", grammars=grammars, nlp_config=nlp, max_rows=10_000,
                               max_depth=settings.max_depth, max_nodes=settings.max_nodes,
                               max_backtracks=settings.max_backtracks)
        r = evaluator.pipeline.answer(ex["question"], env, opts)
        res = r.get("result") or {}
        if ex["label"] == "gold":
            if not (res.get("kind") == "table" and rows_equal(res.get("rows", []), ex["expected_rows"])):
                continue
            stats["verified_gold"] += 1
        else:
            if r["status"] != "answered" or not (res.get("kind") == "value" or res.get("rows")):
                continue
            stats["accepted_silver"] += 1
        ctx = evaluator.pipeline.analyze(ex["question"], env, nlp).context
        sources: dict[str, Any] = {"schema": env.schema, "input": ctx, "database": env.database}
        engine = TransitionEngine(Context(sources, limit=200), settings.max_depth, settings.max_nodes)
        grammar = _compiled(dict(grammars)[r["grammar"]]).require_ok()
        state = engine.initial_state(grammar)
        feat = StepFeatures(ctx)
        steps = []
        for aid in r["trajectory"]:
            actions = engine.available_actions(state)
            ids = [a.id for a in actions]
            y = ids.index(aid)
            if len(actions) > 1:
                steps.append({"texts": [option_text(state, a) for a in actions], "sym": feat(state, actions),
                              "y": y})
            state = engine.transition(state, actions[y])
            stats["steps"] += 1
        stats["choice_steps"] += len(steps)
        out.append({"group": ex["group"], "label": ex["label"], "question": question_text(ctx), "steps": steps})
    return out, stats


class Encoded:
    """Tenseurs d'un ensemble d'étapes (questions et options lues une fois par l'encodeur gelé)."""

    def __init__(self, items: list[dict[str, Any]], reader: LiquidReader, ablate: bool = False):
        import torch

        self.rows = [(qi, s) for qi, it in enumerate(items) for s in it["steps"]]
        self.q = [torch.from_numpy(reader.tokens(it["question"])) for it in items]
        self.items = items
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
        y = torch.zeros(len(rows), dtype=torch.long)
        for b, (qi, s) in enumerate(rows):
            q = self.q[qi]
            qtok[b, : len(q)] = q
            qmask[b, : len(q)] = True
            n = len(s["texts"])
            opt[b, :n] = torch.from_numpy(self.reader.pooled(s["texts"]))
            sym[b, :n] = torch.from_numpy(s["sym"])
            omask[b, :n] = True
            y[b] = s["y"]
        if self.ablate:
            qtok.zero_()
            opt.zero_()
        return qtok, qmask, opt, sym, omask, y


def logits_of(head: Any, data: Encoded) -> list[np.ndarray]:
    import torch

    head.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(data.rows), 128):
            idx = list(range(i, min(i + 128, len(data.rows))))
            qtok, qmask, opt, sym, omask, _ = data.batch(idx)
            z = head(qtok, qmask, opt, sym, omask)
            for b, j in enumerate(idx):
                out.append(z[b, : len(data.rows[j][1]["texts"])].numpy().astype(np.float64))
    return out


def softmax(z: np.ndarray, t: float = 1.0) -> np.ndarray:
    e = np.exp((z - z.max()) / t)
    return e / e.sum()


def ece(probs: list[np.ndarray], ys: list[int], bins: int = 10) -> float:
    conf = np.array([p.max() for p in probs])
    hit = np.array([int(np.argmax(p) == y) for p, y in zip(probs, ys)])
    total = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            total += m.mean() * abs(conf[m].mean() - hit[m].mean())
    return float(total)


def train(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from torch.nn import functional as F

    from ...services import example_grammar, pipeline

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    corpus = Corpus(settings.benchmark_dir).require()
    evaluator = CorpusEvaluator(corpus, pipeline(), example_grammar)
    grammars = [(g, example_grammar(g)) for g in settings.question_grammars]
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="gp-reader-") as tmp:
        envs: dict[str, Any] = {}
        try:
            train_ex = gold_examples(evaluator, "train")
            cal_ex = gold_examples(evaluator, "validation")
            if args.synthetic:
                train_ex += silver_examples(evaluator, "train", args.synthetic, Path(tmp), envs, args.seed)
                cal_ex += silver_examples(evaluator, "validation", args.synthetic, Path(tmp), envs, args.seed + 1)
            train_items, train_stats = collect(evaluator, train_ex, grammars, Path(tmp), envs)
            cal_items, cal_stats = collect(evaluator, cal_ex, grammars, Path(tmp), envs)
        finally:
            for env in envs.values():
                env.database.dispose()
    print(f"trajectoires : train {train_stats} ; calibration {cal_stats} ({time.perf_counter() - t0:.1f} s)")

    reader = LiquidReader(args.reader, args.revision)
    t1 = time.perf_counter()
    texts = sorted({t for it in train_items + cal_items for s in it["steps"] for t in s["texts"]})
    reader.pooled(texts)
    for it in train_items + cal_items:
        reader.tokens(it["question"])
    print(f"lecture gelée : {len(texts)} options, {len(train_items) + len(cal_items)} questions "
          f"({time.perf_counter() - t1:.1f} s)")

    groups = sorted({it["group"] for it in train_items})
    rng.shuffle(groups)
    held = set(groups[: max(1, len(groups) // 5)])
    fit = Encoded([it for it in train_items if it["group"] not in held], reader, args.ablate_reader)
    dev = Encoded([it for it in train_items if it["group"] in held], reader, args.ablate_reader)
    cal = Encoded(cal_items, reader, args.ablate_reader)

    head = ReaderHead(reader.dim, args.dim)
    # centrage : moyenne des plongements lus à l'entraînement (options + jetons des questions)
    train_vecs = np.concatenate([reader.pooled(texts)] + [reader.tokens(it["question"]) for it in train_items])
    head.mu.copy_(torch.from_numpy(train_vecs.mean(0)))
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-3)
    best, best_state, bad, history = -1.0, None, 0, []
    order = list(range(len(fit.rows)))
    for epoch in range(1, args.epochs + 1):
        head.train()
        rng.shuffle(order)
        total = 0.0
        for i in range(0, len(order), args.batch):
            qtok, qmask, o, sym, omask, y = fit.batch(order[i:i + args.batch])
            loss = F.cross_entropy(head(qtok, qmask, o, sym, omask), y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(y)
        z = logits_of(head, dev)
        acc = float(np.mean([int(np.argmax(l) == s["y"]) for l, (_, s) in zip(z, dev.rows)])) if dev.rows else 0.0
        history.append({"epoch": epoch, "loss": round(total / max(len(order), 1), 4), "dev_choice_accuracy": round(acc, 4)})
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

    # calibration (split `validation`, domaines jamais vus à l'entraînement)
    z = logits_of(head, cal)
    ys = [s["y"] for _, s in cal.rows]
    T = fit_temperature(z, ys)
    raw = [softmax(l) for l in z]
    probs = [softmax(l, T) for l in z]
    qhat = conformal_qhat([p[y] for p, y in zip(probs, ys)], args.alpha)
    calib = Calibration(temperature=T, qhat=qhat, alpha=args.alpha, n=len(ys))
    sets = [calib.prediction_set(p) for p in probs]
    mu = head.mu.numpy()

    def unit(v: np.ndarray) -> np.ndarray:
        v = v - mu
        return v / max(float(np.linalg.norm(v)), 1e-9)

    train_q = np.stack([unit(reader.pooled([it["question"]])[0]) for it in train_items])
    sims = [float((train_q @ unit(reader.pooled([it["question"]])[0])).max()) for it in cal_items]
    calib.ood_threshold = float(np.quantile(sims, 0.05)) if sims else -1.0
    calib.metrics = {
        "calibration_steps": len(ys),
        "choice_accuracy": round(float(np.mean([int(np.argmax(p) == y) for p, y in zip(probs, ys)])), 4),
        "ece_before": round(ece(raw, ys), 4), "ece_after": round(ece(probs, ys), 4),
        "set_coverage": round(float(np.mean([y in s for s, y in zip(sets, ys)])), 4),
        "mean_set_size": round(float(np.mean([len(s) for s in sets])), 3),
        "singleton_rate": round(float(np.mean([len(s) == 1 for s in sets])), 4),
        "empty_set_rate": round(float(np.mean([len(s) == 0 for s in sets])), 4),
        "ood_similarity_quantile_05": round(calib.ood_threshold, 4)}
    print("calibration :", json.dumps({"temperature": round(T, 3), "qhat": round(qhat, 4), **calib.metrics}))

    meta = {"trained_at": time.strftime("%Y-%m-%d %H:%M"), "train": train_stats, "calibration": cal_stats,
            "dev_choice_accuracy": round(best, 4), "history": history, "params_head": sum(p.numel() for p in head.parameters()),
            "reader": args.reader, "revision": args.revision, "dim": args.dim, "seed": args.seed, "ablate_reader": args.ablate_reader,
            "teacher": "HeuristicDecisionModel, trajectoires vérifiées par le résultat exécuté"}
    bundle = ReaderBundle(head, calib, args.reader, args.revision, train_q.astype(np.float32), meta)
    out = Path(args.out) if args.out else checkpoint_path()
    bundle.save(out)
    print(f"enregistré : {out} ({out.stat().st_size / 1e6:.2f} Mo, tête {meta['params_head']} paramètres)")
    return {"meta": meta, "calibration": calib.__dict__}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reader", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--dim", type=int, default=96)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--synthetic", type=int, default=120,
                    help="questions synthétiques (étiquette argent) par domaine d'entraînement/calibration ; 0 = corpus seul")
    ap.add_argument("--ablate-reader", action="store_true", help="ablation : sans l'encodeur (zéros à sa place)")
    train(ap.parse_args())


if __name__ == "__main__":
    main()
