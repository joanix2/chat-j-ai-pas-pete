# Journal d'expériences

Tous les chiffres proviennent de runs réellement exécutés (`data/experiments/runs/<id>/`), sur Spider dev
(1 034 exemples, 20 bases jamais vues par le système), évalués par l'évaluateur officiel. Machine : 12 cœurs CPU,
15 Go de RAM ; les LLM tournent sur CPU (llama.cpp, Q4_K_M). Aucune base de Spider n'a servi à entraîner quoi que ce
soit ; aucun fine-tuning.

## Couverture DSL de Spider dev (statique, `sql_coverage`)

| Tier | Définition | Part cumulée |
|---|---|---|
| current | ce que la grammaire `relational_input` exprimait avant H1 | 43,5 % (450) |
| + sort_limit | + ORDER BY / LIMIT | 59,5 % |
| flat | + GROUP BY/HAVING complexes, plusieurs agrégats, arithmétique… (sans imbrication) | 84,6 % |
| nested | sous-requêtes, INTERSECT / UNION / EXCEPT | 100 % |

Le plafond du système de départ est donc 43,5 % ; le reste est compté comme échec `unsupported_by_dsl`, jamais
exclu.

## Ligne de base (2026-12-02) — `baseline-dev-heuristic-v1`, `baseline-dev-random-v1`

| Moteur | EX | EM | DSL valide | `answered` | précision des `answered` | rappel de liaison |
|---|---|---|---|---|---|---|
| heuristic | **22,9 %** | 12,4 % | 99,1 % | 21,3 % | 56,8 % | 0,55 |
| random (transitions autorisées tirées au hasard) | 8,9 % | 4,6 % | 98,7 % | 0 % | — | 0,55 |

EX de `heuristic` par difficulté : easy 46,4 %, medium 21,5 %, hard 6,9 %, extra 8,4 %.
Par tier : current 41,6 % (450), flat 13,5 %, sort_limit 4,2 %, nested 5,0 %.

Taxonomie (heuristic) : `unsupported_by_dsl` 534, `correct` 142, `select` 141, `equivalent_other` 95,
`tables` 73, `where_columns` 33, `where_operators` 7, `joins` 6, `no_program` 3.

**Lecture.** Le graphe seul (random) donne déjà 8,9 % : la validité structurelle est garantie (98,7 % de DSL
valide), mais la sémantique non. Les règles triplent ce score. Sur le sous-ensemble exprimable, l'heuristique
atteint 41,6 % ; ses erreurs principales sont la projection (`select` : quelles colonnes afficher) et le choix des
tables. **Résultat négatif notable** : 43 % des réponses marquées `answered` sont fausses sur Spider, contre 0 % sur
le corpus interne : les garde-fous du statut ont été mis au point sur ce corpus et ne généralisent pas.

## Observations préliminaires (petits échantillons, non concluantes)

- `llm_sql` avec qwen2.5-coder-1.5B : 8/8 sur un échantillon de concert_singer ; qwen2.5-0.5B : 3/8.
  **Biais à documenter** : les modèles « coder » ont très probablement vu Spider (contamination), ce qui avantage les
  baselines SQL directes par rapport au moteur symbolique.
- Moteur `llm` (une décision LLM par transition) : 20 à 30 s par question sur CPU, malgré la réutilisation du cache
  KV, car le retour arrière multiplie les appels (98 à 180 par question avant optimisation). **Résultat négatif** :
  une décision neuronale par transition est coûteuse ; les transitions déterministes ou triviales doivent être
  tranchées sans LLM (piste : n'appeler le LLM que pour les choix réellement ambigus).
- Trajectoires de référence sur concert_singer : 14 exemples atteignables, 29 non atteignables, 2 hors budget ;
  exactitude des transitions de l'heuristique 0,93 sur les atteignables (~290 ms d'oracle par exemple).

## Campagne v1 (en cours) — `scripts/campaign_v1.sh`

Système inchangé ; tous les moteurs sur Spider dev complet, puis l'effet de la taille du modèle sur un
sous-échantillon déterministe 1/5. Résultats ajoutés ici à la fin de chaque run.

## H1 — ORDER BY / LIMIT

*Hypothèse* : 16 % de Spider dev ne demande, en plus du tier `current`, qu'un tri et/ou une limite (superlatifs
« the youngest », ordre explicite « in descending order of », « top 3 »). Les ajouter à la grammaire comme transitions
typées doit augmenter l'EX sans régression sur `current`.

*Modifications* : `OrderingExtractor` (NLP, en/fr), fournisseurs `input.*orderings`, `input.order_limits`,
`input.sort_columns`, règles `Sorted` / `SortedL` / `Shown` dans `relational_input.bnf`, garde-fou « colonne de tri
devinée » dans `semantic_gaps`.

*Mise au point* : une seule base (concert_singer, 45 questions) : EX inchangé (11/45). Les échecs restants y
demandent 3+ colonnes, un tri sur un agrégat, des comparateurs d'années ou des sous-requêtes.

*Mesure complète* : run `h1-dev-heuristic-sortlimit` (résultats ci-dessous).
