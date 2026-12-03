#!/usr/bin/env bash
# Lance un run du benchmark depuis un instantané du code (app/ + examples/), pour que le développement en cours ne
# contamine pas la mesure ; l'empreinte `tree_hash` est enregistrée dans config.json.
# Usage : scripts/snapshot_run.sh <dossier-instantané> <arguments de app.benchmarks.runner ...>
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; SNAP=$1; shift
rm -rf "$SNAP"; mkdir -p "$SNAP"; cp -r "$ROOT/app" "$ROOT/examples" "$SNAP/"
find "$SNAP" -name __pycache__ -prune -exec rm -rf {} +
cd "$SNAP"; . "$ROOT/.venv/bin/activate"
export GP_DATA_DIR="$ROOT/data" GP_EXTERNAL_DIR="$ROOT/external_benchmarks" NLTK_DATA="$ROOT/.venv/nltk_data"
python -W ignore -m app.benchmarks.runner "$@"
