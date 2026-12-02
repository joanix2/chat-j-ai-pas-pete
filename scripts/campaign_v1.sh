#!/usr/bin/env bash
# Campagne v1 (2026-12-02) : premières mesures de tous les moteurs sur Spider dev, grammaire relational_input
# inchangée. Lancée depuis un instantané du code (empreinte `tree_hash` dans config.json de chaque run).
# Usage : scripts/campaign_v1.sh <dossier-instantané>   (GP_DATA_DIR / GP_EXTERNAL_DIR pointent vers le dépôt)
set -uo pipefail
SNAP="$1"; cd "$SNAP"
PY="${PYTHON:-python}"
run() { echo "=== $*"; nice -n 5 "$PY" -W ignore -m app.benchmarks.runner "$@" 2>&1 | grep -A14 "^run " ; }
H="Campagne v1 : mesure initiale, aucune modification du système"
# A. Spider dev complet (1034)
run --engine heuristic --oracle --run-id v1-dev-heuristic-oracle --hypothesis "$H"
run --engine llm_sql --param model=qwen2.5-coder-1.5b-instruct-q4_k_m.gguf --run-id v1-dev-llmsql-coder1.5b --hypothesis "$H"
run --engine llm_sql_constrained --param model=qwen2.5-coder-1.5b-instruct-q4_k_m.gguf --run-id v1-dev-llmsqlc-coder1.5b --hypothesis "$H"
run --engine embedding --run-id v1-dev-embedding --hypothesis "$H"
run --engine hybrid --run-id v1-dev-hybrid --hypothesis "$H"
run --engine energy --run-id v1-dev-energy --hypothesis "$H"
run --engine beam --run-id v1-dev-beam4 --hypothesis "$H"
# B. Sous-échantillon déterministe 1/5 (207) : effet de la taille du modèle, avec et sans moteur symbolique
for m in LFM2-350M-Q4_K_M.gguf qwen2.5-0.5b-instruct-q4_k_m.gguf LFM2-1.2B-Q4_K_M.gguf; do
  n=$(echo "$m" | cut -d- -f1-2 | tr 'A-Z.' 'a-z_')
  run --engine llm_sql --stride 5 --param model=$m --run-id v1-s5-llmsql-$n --hypothesis "$H"
done
run --engine llm --stride 5 --param model=LFM2-350M-Q4_K_M.gguf --run-id v1-s5-llm-lfm2_350m --hypothesis "$H"
run --engine llm --stride 5 --param model=qwen2.5-0.5b-instruct-q4_k_m.gguf --run-id v1-s5-llm-qwen2_5-0_5b --hypothesis "$H"
run --engine llm --stride 10 --param model=qwen2.5-coder-1.5b-instruct-q4_k_m.gguf --run-id v1-s10-llm-coder1.5b --hypothesis "$H"
echo "=== campagne v1 terminée"
