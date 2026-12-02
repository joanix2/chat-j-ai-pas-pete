#!/usr/bin/env bash
# Récupère Spider 1.0 (split dev + bases dev) et l'évaluateur officiel depuis leurs sources officielles.
#   - données : https://yale-lily.github.io/spider (archive spider_data.zip, Google Drive)
#   - évaluateur : https://github.com/taoyds/test-suite-sql-eval
# Option --test-suite : bases distillées du test suite (Test Suite Accuracy), ~ plusieurs Go.
# Les fichiers vont dans $GP_EXTERNAL_DIR (défaut : external_benchmarks/, ignoré par git).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${GP_EXTERNAL_DIR:-$ROOT/external_benchmarks}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$OUT/spider"
python3 -m venv "$TMP/venv" && "$TMP/venv/bin/pip" -q install gdown

if [ ! -f "$OUT/test-suite-sql-eval/evaluation.py" ]; then
  git clone -q --depth 1 https://github.com/taoyds/test-suite-sql-eval.git "$OUT/test-suite-sql-eval"
  rm -rf "$OUT/test-suite-sql-eval/.git"
fi

if [ ! -f "$OUT/spider/dev.json" ]; then
  "$TMP/venv/bin/gdown" -q 1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J -O "$TMP/spider_data.zip"
  unzip -q -j -o "$TMP/spider_data.zip" spider_data/dev.json spider_data/tables.json spider_data/dev_gold.sql \
    spider_data/README.txt -d "$OUT/spider"
  dbs=$(python3 -c "import json,sys;print(' '.join(sorted({e['db_id'] for e in json.load(open(sys.argv[1]))})))" "$OUT/spider/dev.json")
  for d in $dbs; do unzip -q -o "$TMP/spider_data.zip" "spider_data/database/$d/*" -d "$TMP/x"; done
  mkdir -p "$OUT/spider/database" && cp -r "$TMP/x/spider_data/database/"* "$OUT/spider/database/"
fi

if [ "${1:-}" = "--test-suite" ]; then
  "$TMP/venv/bin/gdown" -q 1mkCx2GOFIqNesD4y8TDAO1yX1QZORP5w -O "$TMP/testsuite_database.zip"
  unzip -q -o "$TMP/testsuite_database.zip" -d "$TMP/ts"
  cp -r "$TMP/ts/database/"* "$OUT/test-suite-sql-eval/database/"
fi
echo "Spider prêt dans $OUT"
