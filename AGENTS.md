# AGENTS.md — contexte de travail pour les agents (et les humains)

Ce fichier est le point d'entrée du contexte du projet. Il est versionné ; le tenir à jour à chaque étape notable
(nouvelle hypothèse mesurée, décision d'architecture, changement de protocole). Le détail vit dans `docs/` :
- `docs/EXPERIMENTS.md` : journal de toutes les mesures (chiffres issus de runs réels uniquement) ;
- `docs/DECISIONS.md` : décisions d'architecture, leur motif et ce qui les remettrait en cause ;
- `docs/BENCHMARK.md` : plateforme, données, moteurs, métriques, protocole ;
- `docs/plans/` : plans approuvés (ex. `liquidnet.md`) ;
- `README.md` : application (cinq onglets), lancement, limites connues.

Langue du dépôt : **français** (docs, commentaires, messages). Code et identifiants en anglais.

## Objectif

Plateforme neuro-symbolique Text-to-SQL : question → programme typé (grammaire contextuelle + fournisseurs
symboliques) → SQL → SQLite. Hypothèse de recherche : un graphe de transitions typées guidé par le schéma UML permet
à un **petit modèle de décision** (pas un LLM génératif) de généraliser à des schémas métier inconnus, sans
entraînement par domaine, et de rivaliser avec un 7B sans moteur symbolique.

**Cible produit** (fixée le 2026-12-02) : < 200 ms par question sur CPU, ≥ 95 % de réponses justes. Sur Spider
ouvert, 95 % d'EX est irréaliste ; la cible se mesure comme **précision des réponses marquées `answered`**, avec la
couverture rapportée à part (refuser plutôt que se tromper). Toujours rapporter la latence p50 / p95 avec
l'exactitude.

## Règles non négociables (issues du cahier des charges)

- Ne jamais exclure silencieusement un exemple : hors couverture DSL = exécuté et compté (`unsupported_by_dsl`).
- Les chiffres affichés ou écrits viennent **exclusivement** de runs réellement exécutés (`data/experiments/runs/`).
- Spider **dev** sert au développement ; le split **test** (dans l'archive, non extrait) est réservé à l'évaluation
  finale (`--final`). Ne jamais régler quoi que ce soit sur test. Les jeux hors distribution (Spider-CG,
  Dr.Spider, MultiSpider) serviront aussi d'évaluation finale.
- Pas de recréation manuelle d'exemples quand un dataset scientifique existe.
- Le neuronal est un **modèle de décision** (encodeur / réseau + tête de choix sur les transitions autorisées),
  pas un décodeur génératif. Les LLM génératifs (`llm`, `llm_sql*`) ne sont que des contrôles et baselines.
- Entraînement autorisé : têtes / petits réseaux sur **Spider train** (140 bases disjointes des 20 bases de dev),
  étiquettes par exécution ; encodeurs gelés ; pas de fine-tuning d'encodeur.
- Aucune règle ne doit contenir de mot propre à une base : tout se déduit du schéma, du contenu de la base et de
  la syntaxe de la question.

## Carte du code

| Zone | Rôle |
|---|---|
| `app/core/nlp/` | analyse spaCy, extracteurs (valeurs, opérateurs, ordre…), liaison au schéma (`schema_linking.py`, lieur mis en cache par base) |
| `examples/relational_input.bnf` | grammaire contextuelle des questions relationnelles (Lark) |
| `app/core/providers/` | fournisseurs `@input.*`, `@relational.*` (candidats autorisés à chaque transition) |
| `app/core/constraints.py` | contraintes (`compatible`, `unused`, plages numériques…) |
| `app/core/decision/` | modèles de décision : `heuristic.py` (règles), `reader.py` (encodeur gelé + tête), `liquidnet.py` (réseau liquide conditionné par le schéma), `models.py` (`ProductDecisionModel`), `factory.py` |
| `app/relational/plan.py`, `app/compilers/sql.py` | plan relationnel, validation, compilation SQLGlot |
| `app/db/profiles.py` | profil du contenu des colonnes (plages numériques, texte numérique) |
| `app/benchmarks/` | runner, évaluateur officiel Spider, oracle par exécution (`reference.py`), taxonomie, moteurs (`engines.py`) |
| `app/benchmarks/datasets/sqlite_schema.py` | import SQLite → schéma UML (cardinalités, alias courts générés) |

## Lancer

```bash
. .venv/bin/activate
export GP_DATA_DIR="$PWD/data" GP_EXTERNAL_DIR="$PWD/external_benchmarks" NLTK_DATA="$PWD/.venv/nltk_data"
python -m pytest -q                                   # ~20 s, ne touche pas data/
scripts/snapshot_run.sh /tmp/snap --engine heuristic --run-id <id> --hypothesis "…"   # mesure complète
scripts/dev_compare.sh <id> <run-ref> concert_singer world_1                      # mise au point sur quelques bases
PYTHONPATH=. python scripts/trace_question.py "What region is Kabul in?"           # décisions d'une question
python scripts/collect_labels.py 3000 data/models/spider/items_…pkl                 # étiquettes Spider train (~2 h)
python -m app.core.decision.liquidnet_train --items … --out data/models/liquidnet_spider.pt [--schema-encoder liquid] [--no-condition]
```

## Protocole d'une hypothèse

1. Diagnostic sur la taxonomie d'erreurs agrégée d'un run complet (pas sur des exemples choisis).
2. Modification générale ; mise au point sur 1 à 8 bases de dev (`dev_compare.sh`).
3. Tests (`pytest -q`), puis **mesure complète depuis un instantané** (`snapshot_run.sh`), gains / pertes par
   exemple contre le run précédent, latence.
4. Consigner dans `docs/EXPERIMENTS.md` (y compris les résultats négatifs et les pertes) ; décision dans
   `docs/DECISIONS.md` si l'architecture change ; mettre à jour la section « État » ci-dessous.

Ne committer que sur demande ; branche de travail `benchmark-platform`.

## État (2026-12-03)

Spider dev (1 034, évaluateur officiel), moteur `heuristic` :

| Run | EX | `answered` / précision | p50 |
|---|---|---|---|
| `baseline-dev-heuristic-v1` (grammaire d'origine) | 22,9 % | 220 / 56,8 % | 37 ms |
| `h6-dev-heuristic` (H1–H6) | **34,4 %** | 306 / 67,0 % | 35 ms |

- Plafond du graphe (réponse atteignable, H1–H3) : 39,3 % ; premier facteur limitant = expressivité de la grammaire
  (sous-requêtes, HAVING, INTERSECT/EXCEPT, COUNT DISTINCT : ~40 % de Spider dev hors grammaire).
- Baseline `llm_sql` qwen2.5-coder-1.5B : 60,3 % mais 5,5 s / question, sans abstention, contamination Spider
  probable. Un LLM généraliste qui choisit les transitions : 9–11 % (≈ hasard).
- Tête `reader_liquid` (LFM2.5-230M gelé, entraînée sur Spider train) : 28,5 %, ~270 ms ; combinée aux règles
  28,9 % : résultat négatif (l'encodeur lit la question sans le schéma).
- **En cours** : `liquidnet` (plan `docs/plans/liquidnet.md`) — méta-réseau sur le graphe UML (une fois par base) qui
  règle une cellule CfC ; la question seule entre dans la cellule. Collecte d'étiquettes Spider train en cours
  (`data/models/spider/items_liquidnet_train3000_seed0.pkl`), puis entraînement de 3 variantes (méta-réseau
  statique, contextuel LFM2.5, ablation sans conditionnement) et mesure sur dev.

Pistes suivantes : HAVING et COUNT(DISTINCT) dans la grammaire ; synonymes de colonnes ; « how many total X » ;
baselines 7B (GPU nécessaire) ; adaptateurs Spider-CG / Dr.Spider / MultiSpider ; bases distillées TS.

## Pièges connus

- **Valeurs par défaut des moteurs** : `engine_options` doit transmettre les défauts non-options (ex.
  `rules_weight`) au modèle de décision (corrigé, testé) — un moteur combiné qui donne exactement les mêmes
  résultats qu'un autre est suspect.
- **LFM2 dans llama.cpp** : couches récurrentes, pas de troncature du cache à un préfixe ; `LLMScorer._eval` vide
  le cache et désactive la réutilisation pour ces modèles.
- **Latence** : toute structure dépendant de la base (index des valeurs, vocabulaire de correction, encodage du
  schéma) doit être construite une fois par base, jamais par question.
- **Mesures de latence** : à refaire machine au repos ; noter la charge quand d'autres runs tournent.
- **Années** : beaucoup de colonnes « Year » sont du TEXT dans Spider ; le profil `numeric_text` les rend
  comparables aux nombres (validation tolérante dans `plan.py`).
- `pkill -f <motif>` peut tuer le shell qui le lance si le motif apparaît dans sa propre ligne de commande.
- Disque presque plein (~9 Go libres) : éviter de multiplier les instantanés et les modèles téléchargés.

## Machine

12 cœurs CPU, 15 Go de RAM, GPU 4 Go (torch CPU uniquement). LLM via llama.cpp (GGUF Q4_K_M dans
`data/models/gguf/`). Encodeurs en cache Hugging Face local : LFM2.5-Encoder-230M, camembert-base,
paraphrase-multilingual-MiniLM-L12-v2.
