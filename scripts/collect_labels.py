"""Collecte des décisions étiquetées par exécution sur Spider train (entrée de `liquidnet_train`).

    python scripts/collect_labels.py 3000 data/models/spider/items_liquidnet_train3000_seed0.pkl

À lancer depuis un instantané du code (les résultats ne doivent pas dépendre de modifications en cours) ;
environ 2 h pour 3 000 questions sur 12 cœurs.
"""
import json
import pickle
import sys
import time

from app.core.decision.reader_train import collect_spider, spider_examples
from app.services import example_grammar

n, out = int(sys.argv[1]), sys.argv[2]
t = time.time()
items, st = collect_spider(spider_examples("train", n, 0), example_grammar("relational_input"), 2000)
pickle.dump({"items": items, "stats": st}, open(out, "wb"))
print("terminé", json.dumps(st), f"{time.time() - t:.0f} s", flush=True)
