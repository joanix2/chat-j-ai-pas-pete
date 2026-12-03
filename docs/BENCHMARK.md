# Plateforme de benchmark Text-to-SQL

Objectif : mesurer si un graphe de transitions typées (grammaire contextuelle + fournisseurs symboliques) permet à
un petit modèle neuronal, **sans entraînement sur le domaine**, de traduire une question en SQL sur un schéma inconnu.

## Données (sources officielles uniquement)

| Dataset | État | Source |
|---|---|---|
| Spider dev (1 034 ex., 20 bases) | **importé** | `spider_data.zip` officiel (`scripts/fetch_spider.sh`) |
| Spider test-suite (TS) | évaluateur importé ; **bases distillées non téléchargeables** (quota Google Drive) | `taoyds/test-suite-sql-eval` |
| MultiSpider (fr), Dr.Spider, Spider-CG, BIRD, SynSQL-2.5M | prévus (`app/benchmarks/datasets/__init__.py:PLANNED`) | — |

Tout est placé dans `external_benchmarks/` (ignoré par git ; chemin modifiable par `GP_EXTERNAL_DIR`).
Aucun exemple n'est recréé à la main.

```bash
scripts/fetch_spider.sh            # Spider + évaluateur officiel
scripts/fetch_spider.sh --test-suite   # + bases distillées (TS), si Drive le permet
pip install -r requirements-bench.txt  # nltk, sqlparse, llama-cpp-python, sentence-transformers
```

## Chaîne

```
dataset officiel ──> Example (IR commune : app/benchmarks/datasets/ir.py)
   │                    ├─ difficulté officielle (Evaluator.eval_hardness)
   │                    └─ couverture DSL (sql_coverage.tier : current / sort_limit / flat / nested + bloqueurs)
   ├─ base SQLite ──> Schema UML (sqlite_schema.import_sqlite : types, PK/FK, cardinalités inférées)
   └─ question ──> moteur (engines.ENGINES) ──> SQL prédit
                     │
                     ├─ EX / EM / TS : évaluateur officiel (official_eval.SpiderScorer + evaluation.py --etype all)
                     ├─ faits SQL gold/prédit, première divergence, catégorie d'erreur (sql_compare)
                     └─ trajectoire de référence (reference.py, option --oracle)
```

Rien n'est exclu silencieusement : un exemple hors couverture DSL est **exécuté et compté** ; il reçoit la catégorie
`unsupported_by_dsl` s'il échoue. Les résumés donnent à la fois le score global (1 034) et le score sur le
sous-ensemble couvert (`baseline_subset`, `by_tier`).

## Moteurs (interface commune)

Un moteur de décision reçoit l'état courant, la question, le contexte sémantique et les transitions **autorisées** ;
il renvoie un score par transition (`app/core/decision/scoring.py:TransitionScorer`). Le graphe garantit la validité.

| Nom | Famille | Description |
|---|---|---|
| `heuristic` | symbolique | règles syntaxiques / symboliques existantes |
| `random` | contrôle | tirage uniforme parmi les transitions autorisées (borne basse) |
| `embedding` | neuronal | cosinus question / description de la transition (encodeur préentraîné) |
| `reader_liquid`, `reader_camembert` | **décision (cible)** | encodeur gelé + tête de choix sur les transitions autorisées, sans décodeur |
| `liquidnet`, `rules_liquidnet` | **décision (cible)** | réseau liquide (CfC) réglé par un méta-réseau qui lit le schéma UML une fois par base ; la question seule entre dans la cellule (`core/decision/liquidnet.py`) |
| `llm` | contrôle | LLM génératif local GGUF, logits lus sur les lettres des options autorisées (masquage), débiaisage par permutation |
| `beam`, `llm_beam` | recherche | beam search sur le graphe, scores heuristiques ou LLM |
| `energy` | neuronal | énergie inspirée de JEPA : simulation gloutonne de l'état final, couverture + distance sémantique |
| `hybrid` | hybride | somme pondérée de log-softmax (défaut : règles 1.0 + embeddings 0.5) |
| `llm_sql` | baseline | même LLM, SQL généré librement (invite « code representation ») |
| `llm_sql_constrained` | baseline | idem, décodage contraint par une GBNF dérivée du schéma (inspiré de PICARD) |

Paramètres : `--param model=<fichier.gguf>` (dans `data/models/gguf/`), `encoder=…`, `parts={"heuristic":1,"llm":1}`,
`beam=4`, `samples=6`, etc. Aucun fine-tuning en phase 1.

## Métriques

| Métrique | Définition |
|---|---|
| EX | exécution, évaluateur officiel (`exec_eval.eval_exec_match`) |
| EM | exact set match officiel (valeurs ignorées, comme Spider) ; les alias de projection sont retirés avant (`for_evaluation`) car `process_sql` ne les accepte pas |
| TS | test-suite accuracy (même code, bases distillées) — non mesurable tant que les bases manquent |
| DSL valide | une dérivation complète a été produite et compilée |
| answered / answered_correct | le pipeline présente la réponse comme fiable ; précision de ces réponses |
| Schema linking | rappel / précision des tables et colonnes liées par rapport au gold |
| Transition accuracy | part des décisions identiques à celles d'une trajectoire de référence (option `--oracle`) |
| reachable rate | part des exemples dont la dénotation gold est atteignable dans le graphe (budget `--oracle-budget`) |
| Couverture DSL | `by_tier` : current, sort_limit, flat, nested (statique, sqlglot) |
| Latence | moyenne, p50, p95, p99 par exemple |
| Ressources | RSS max, nombre de décisions, jetons LLM consommés |

**Trajectoire de référence.** La recherche d'oracle existante (`core/decision/oracle.py`) explore le graphe et
accepte la première feuille dont le résultat d'exécution est égal à celui du gold (DISTINCT retiré, comparaison
ordonnée seulement si le gold a un ORDER BY). Plusieurs trajectoires peuvent être équivalentes : on compare la
trajectoire du moteur à la référence pas à pas, et la **première divergence** (pas, choix, bon choix, options) est
conservée. Généralisation à des schémas inconnus : aucune base de Spider dev n'est vue par le système (pas
d'entraînement) ; la généralisation compositionnelle et la robustesse attendent Spider-CG et Dr.Spider.

## Taxonomie des erreurs

`sql_compare.categorize` : `correct`, `equivalent_other` (EX juste, structure différente), `unsupported_by_dsl`,
`no_program`, `execution_error`, puis la première composante divergente dans l'ordre
`tables → joins → select → aggregation → where_columns → where_operators → where_values → group_by → order_limit →
distinct`, sinon `result_only`. Disponible par difficulté (`categories_by_hardness`).

## Lancer une campagne

```bash
python -m app.benchmarks.runner --engine heuristic --oracle --run-id h1-dev-heuristic \
       --hypothesis "H1 : ORDER BY / LIMIT"
python -m app.benchmarks.runner --engine llm --stride 5 --param model=LFM2-350M-Q4_K_M.gguf
python -m app.benchmarks.runner --resummarize <run> --supported current --supported sort_limit
```

Ou depuis l'onglet **Benchmark** (`/benchmark`) : sélection du dataset, du split, des bases, difficultés,
couverture, moteurs et paramètres ; lancement / interruption ; progression ; résumé, comparaison de runs
(gains / pertes par exemple), filtrage des erreurs, inspection d'un exemple (SQL gold / prédit, faits, trajectoire,
première divergence) ; export JSON / CSV.

Chaque run écrit dans `data/experiments/runs/<id>/` : `config.json` (configuration, commit, `tree_hash` du code,
hypothèse), `records.jsonl` (un enregistrement par exemple), `summary.json`, `pred.txt` / `gold.txt` (format de
l'évaluateur officiel) et `official.json` (sortie de `evaluation.py`). Les campagnes longues sont lancées depuis un
instantané du code (`scripts/campaign_v1.sh`) pour que les modifications en cours ne les contaminent pas.

## Développement / évaluation finale

Spider dev sert au développement. Le split test de Spider (présent dans l'archive officielle, non extrait par
`fetch_spider.sh` pour éviter tout usage accidentel) est réservé à l'évaluation finale. Pour limiter le sur-ajustement : les hypothèses sont formulées à partir de la taxonomie d'erreurs
agrégée, et vérifiées sur une base à la fois (`--db`) avant la mesure complète. Le split `test` exige `--final`
(refusé sinon). Les jeux hors distribution (Dr.Spider, Spider-CG, MultiSpider) serviront d'évaluation finale.
