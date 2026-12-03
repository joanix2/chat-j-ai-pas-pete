"""Entraînement du réseau liquide conditionné par le schéma (`liquidnet.py`) sur Spider train.

Données : décisions étiquetées par exécution (`reader_train.collect_spider`, avec `keys`, `links`, `db_id`). Les
partitions (ajustement, validation, température, quantile conforme) sont des **bases** disjointes ; aucune base de
Spider dev n'est vue.

    python -m app.core.decision.liquidnet_train --items data/models/spider/items_liquidnet_train3000_seed0.pkl \
        --out data/models/liquidnet_spider.pt [--no-condition]
"""
from __future__ import annotations

import argparse
import json
import pickle
import random
import time
from pathlib import Path
from typing import Any

import numpy as np


def prepare(items: list[dict[str, Any]], productions: dict[str, int], schema_encoder: str = "static"
            ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from ...benchmarks.datasets import get_dataset
    from ...db.profiles import column_profiles
    from .liquidnet import node_encoder, option_inputs, question_inputs, schema_inputs, static_embeddings

    emb = static_embeddings()
    ds = get_dataset("spider")
    schemas: dict[str, Any] = {}
    out = []
    for it in items:
        db = it["db_id"]
        if db not in schemas:
            schema = ds.schema(db)
            schemas[db] = schema_inputs(schema, column_profiles(ds.database(db), schema), emb,
                                        node_encoder(schema_encoder))
        s = schemas[db]
        steps = [{"o": option_inputs(st["keys"], s["index"], productions, emb), "sym": st["sym"], "good": st["good"]}
                 for st in it["steps"] if len(st["keys"]) >= 2 and st["good"]]
        if steps:
            out.append({"db": db, "group": it["group"], "q": question_inputs(it["question"], it["links"],
                                                                             s["index"], emb), "steps": steps})
    return out, schemas


def item_logits(net: Any, it: dict[str, Any], schemas: dict[str, Any]) -> list[Any]:
    import torch

    nodes, g = net.encode_schema(schemas[it["db"]])
    qs = net.encode_question(it["q"], nodes, g)
    return [net.score(qs, nodes, st["o"], torch.from_numpy(st["sym"])) for st in it["steps"]]


def evaluate(net: Any, data: list[dict[str, Any]], schemas: dict[str, Any]) -> tuple[float, list, list]:
    import torch

    net.eval()
    ok = n = 0
    logits, ys = [], []
    with torch.no_grad():
        for it in data:
            for z, st in zip(item_logits(net, it, schemas), it["steps"]):
                z = z.numpy().astype(np.float64)
                ok += int(int(np.argmax(z)) in st["good"])
                n += 1
                logits.append(z)
                ys.append(list(st["good"]))
    return ok / max(n, 1), logits, ys


def train(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    from .liquidnet import LiquidBundle, LiquidDecisionNet, static_embeddings
    from .reader import SYM_DIM, Calibration, conformal_qhat, fit_temperature
    from .reader_train import split_groups

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = random.Random(args.seed)
    blob = pickle.loads(Path(args.items).read_bytes())
    items = blob["items"] if isinstance(blob, dict) else blob[0]
    train_items, cal_items = split_groups(items, rng, 0.2, "calibration")
    fit_items, dev_items = split_groups(train_items, rng, 0.2, "validation")
    temp_items, conf_items = split_groups(cal_items, rng, 0.5, "température / quantile")
    labels = sorted({f"{k['rule']}|{k['label']}" for it in fit_items for st in it["steps"] for k in st["keys"]
                     if k.get("kind") == "production"})
    productions = {lab: i + 1 for i, lab in enumerate(labels)}
    t0 = time.perf_counter()
    parts = {}
    schemas: dict[str, Any] = {}
    for name, part in (("fit", fit_items), ("dev", dev_items), ("temperature", temp_items), ("conformal", conf_items)):
        parts[name], s = prepare(part, productions, args.schema_encoder)
        schemas.update(s)
    print("entrées : " + ", ".join(f"{k} {len(v)} questions / {sum(len(i['steps']) for i in v)} décisions"
                                   for k, v in parts.items()) + f" ({time.perf_counter() - t0:.0f} s)", flush=True)

    emb_dim = static_embeddings().dim
    schema_dim = next(iter(schemas.values()))["names"].shape[1]
    net = LiquidDecisionNet(emb_dim, SYM_DIM, len(productions), args.dim, condition=not args.no_condition,
                            schema_dim=schema_dim)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-3)
    best, best_state, bad, history = -1.0, None, 0, []
    fit = parts["fit"]
    for epoch in range(1, args.epochs + 1):
        net.train()
        rng.shuffle(fit)
        total = 0.0
        t1 = time.perf_counter()
        for i in range(0, len(fit), args.batch):
            opt.zero_grad()
            loss = torch.zeros(())
            k = 0
            for it in fit[i:i + args.batch]:
                for z, st in zip(item_logits(net, it, schemas), it["steps"]):
                    loss = loss - (torch.logsumexp(z[st["good"]], 0) - torch.logsumexp(z, 0))
                    k += 1
            (loss / max(k, 1)).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            total += float(loss)
        acc, _, _ = evaluate(net, parts["dev"], schemas)
        history.append({"epoch": epoch, "loss": round(total / max(1, sum(len(i["steps"]) for i in fit)), 4),
                        "dev_choice_accuracy": round(acc, 4)})
        print(f"époque {epoch}/{args.epochs} : loss={history[-1]['loss']}, validation={acc:.4f} "
              f"({time.perf_counter() - t1:.0f} s)", flush=True)
        if acc > best:
            best, best_state, bad = acc, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= args.patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    _, tl, ty = evaluate(net, parts["temperature"], schemas)
    temperature = fit_temperature(tl, ty)
    acc, cl, cy = evaluate(net, parts["conformal"], schemas)
    true_p = []
    for z, y in zip(cl, cy):
        p = np.exp((z - z.max()) / temperature)
        p /= p.sum()
        true_p.append(float(p[y].max()))
    cal = Calibration(temperature=temperature, qhat=conformal_qhat(true_p, args.alpha), alpha=args.alpha,
                      n=len(true_p))
    sets = [cal.prediction_set(np.exp((z - z.max()) / temperature) / np.exp((z - z.max()) / temperature).sum())
            for z in cl]
    cal.metrics = {"choice_accuracy": round(acc, 4), "calibration_decisions": len(cl),
                   "singleton_rate": round(float(np.mean([len(s) == 1 for s in sets])), 4),
                   "set_coverage": round(float(np.mean([any(i in y for i in s) for s, y in zip(sets, cy)])), 4),
                   "mean_set_size": round(float(np.mean([len(s) for s in sets])), 3)}
    meta = {"emb_dim": emb_dim, "sym_dim": SYM_DIM, "d": args.dim, "condition": not args.no_condition,
            "schema_dim": schema_dim, "schema_encoder": args.schema_encoder,
            "best_dev_choice_accuracy": round(best, 4), "history": history, "items": str(args.items),
            "partitions": {k: len(v) for k, v in parts.items()},
            "labels": "Spider train, étiquettes par exécution (oracle du benchmark) ; bases de dev jamais vues",
            "parameters": sum(p.numel() for p in net.parameters())}
    LiquidBundle(net, productions, cal, meta).save(args.out)
    print(f"calibration : {json.dumps(cal.metrics)} ; température {temperature:.3f}, qhat {cal.qhat:.4f}")
    print(f"enregistré : {args.out} ({meta['parameters']} paramètres)")
    return meta


def main() -> None:
    from ...config import settings

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", default=str(settings.models_dir / "liquidnet_spider.pt"))
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--no-condition", action="store_true", help="ablation : sans conditionnement par le schéma")
    ap.add_argument("--schema-encoder", choices=("static", "liquid"), default="static",
                    help="lecture des nœuds du schéma par le méta-réseau (une fois par base)")
    train(ap.parse_args())


if __name__ == "__main__":
    main()
