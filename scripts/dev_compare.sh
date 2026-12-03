#!/usr/bin/env bash
# Mise au point sur quelques bases de Spider dev : run heuristique, puis gains / pertes par exemple contre un run
# de référence complet. Les runs de mise au point vont dans un dossier de données jetable.
# Usage : scripts/dev_compare.sh <run-id> <run-de-référence> <db> [<db> ...]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"; . .venv/bin/activate
SCRATCH="${GP_SCRATCH:-/tmp/gp-dev}"; mkdir -p "$SCRATCH"; ln -sfn "$ROOT/data/models" "$SCRATCH/models"
export GP_DATA_DIR="$SCRATCH" GP_EXTERNAL_DIR="$ROOT/external_benchmarks" NLTK_DATA="$ROOT/.venv/nltk_data"
RUN=$1; REF=$2; shift 2; rm -rf "$SCRATCH/experiments/runs/$RUN"
python -W ignore -m app.benchmarks.runner --engine heuristic $(for d in "$@"; do echo --db "$d"; done) \
  --run-id "$RUN" --no-official 2>&1 | grep -E "^  all|Traceback|Error" || true
python - "$RUN" "$REF" "$SCRATCH" <<'PY'
import json, statistics as st, sys
run, ref, scratch = sys.argv[1:]
a = {d["id"]: d for d in map(json.loads, open(f"data/experiments/runs/{ref}/records.jsonl"))}
b = [json.loads(l) for l in open(f"{scratch}/experiments/runs/{run}/records.jsonl")]
print("référence", sum(a[d["id"]]["exec"] for d in b), "maintenant", sum(d["exec"] for d in b), "/", len(b),
      "p50", st.median(d["ms"] for d in b))
for d in b:
    if a[d["id"]]["exec"] != d["exec"]:
        print("+" if d["exec"] else "-", d["question"], "|", d["pred_sql"])
PY
