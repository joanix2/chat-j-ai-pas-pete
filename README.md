# Neuro-Symbolic Playground

Moteur neuro-symbolique local : **question en langage naturel → programme symbolique (AST / DSL) → SQL → SQLite**.

Aucun modèle génératif ne rédige la réponse. La question est analysée (NLP local). Ses éléments sont reliés au schéma métier. Un modèle de décision choisit pas à pas parmi les seules actions qu'une grammaire contextuelle autorise. L'AST obtenu est validé, compilé en SQL, puis exécuté en lecture seule. La reformulation, le DSL et le SQL affichés sont des rendus déterministes de cet AST. Les résultats viennent de l'exécution.

Contexte de travail (objectif, règles, état, protocole) : [`AGENTS.md`](AGENTS.md).

## Lancement

Python 3.12 ou plus.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt            # application
python -m spacy download fr_core_news_sm
pip install -r requirements-ml.txt         # facultatif : politiques apprises (PyTorch, ncps, LightGBM)
uvicorn app.main:app --reload
```

L'interface est servie sur <http://127.0.0.1:8000> (la racine redirige vers le Chat) et l'OpenAPI sur `/docs`. Les tests se lancent avec `python -m pytest -q` ; ils utilisent un espace de travail temporaire et n'écrivent jamais dans `data/`.

Le front n'a pas de dépendance (pas de Node) : HTML/CSS, modules ES natifs et D3.js v7 embarqué (`app/static/js/vendor/`).

### Configuration (`app/config.py`)

| Variable | Défaut | Rôle |
|---|---|---|
| `GP_DATA_DIR` | `data/` | documents (grammaires, schémas, conversations), une base SQLite par schéma (`databases/`), modèles entraînés (`models/`) |
| `GP_BENCHMARK_DIR` | `neurosymbolic_benchmark/` | corpus du benchmark externe (facultatif, ignoré par git) |
| `GP_REFERENCE_DATE` | date du jour | date de référence des expressions relatives (« le mois dernier ») |
| `GP_TIMEZONE` | `Europe/Paris` | fuseau des dates |

Les limites de dérivation (profondeur 16, 200 nœuds, 300 retours arrière), les grammaires essayées par le pipeline et le nombre de lignes renvoyées sont fixés dans `Settings`.

## Pipeline commun

Les quatre onglets et le benchmark passent tous par `services.answer_question` → `core/pipeline.py`. Il n'existe pas d'autre chemin question → réponse.

```
Question → Syntaxe (15 étapes NLP) → Sémantique (liens au schéma, recherche sémantique) → Contexte symbolique
         → Symbol Providers (@schema, @relational, @input, @database) → Modèle de décision ⇄ Moteur de transitions
         → AST → validation (structure + types) → Compilateur SQL (SQLGlot) → SQLite en lecture seule → Réponse
```

- **Choix de la dérivation.** Le modèle produit une dérivation gloutonne. S'il est conditionné par la question, il produit aussi quelques dérivations tirées selon sa propre distribution. Le pipeline retient la dérivation valide qui utilise le mieux les éléments de la question ; à égalité, la plus probable. C'est un re-classement symbolique explicite.
- **Statuts.** Le statut n'est jamais présumé :
  - `answered` : programme valide, exécuté, et toute information porteuse de sens (valeurs, périodes, comparateurs, agrégats, rôles) est utilisée ;
  - `partial` : programme exécuté, mais une information de la question est ignorée, un nom, adjectif ou participe n'a aucune interprétation (« livrées »), ou le programme s'écarte de la question (colonne choisie sans être nommée, négation, « ou » ou « par X » non traduits, égalité exacte vide sur une valeur inconnue) ;
  - `unreliable` : modèle non conditionné par la question (Random, Weighted, Manual). Le programme est une exploration de la grammaire, pas une réponse ;
  - `failed` : aucun programme valide. La réponse expose ce qui a été compris, les ambiguïtés et une question de clarification. Aucun résultat n'est inventé.
- **Exécution.** Elle se fait en lecture seule : connexion `mode=ro`, `PRAGMA query_only`, autorisateur SQLite (SELECT seulement), délai maximal, nombre de lignes borné et paramètres liés.
- **`BetweenDates(colonne, début, fin)`.** L'intervalle est semi-ouvert, **début inclus, fin exclue** (`début <= colonne < fin`), et compilé en `col >= :p1 AND col < :p2`. Par exemple, « du 1 au 30 novembre 2026 » donne `BetweenDates(col, "2026-11-01", "2026-12-01")`. `Between` garde les bornes incluses de SQL.

## Les cinq onglets

### Syntaxe

Ce sont les 15 étapes du pipeline NLP, chacune désactivable et inspectable (sortie JSON, durée, avertissements) :

1. langue ;
2. Unicode ;
3. typographie ;
4. jetons ;
5. segments protégés ;
6. orthographe (SymSpell et RapidFuzz contre le schéma et les valeurs de la base) ;
7. lemmes ;
8. POS ;
9. dépendances ;
10. NER ;
11. valeurs (nombres en lettres avec text2num, dates avec dateparser et des règles, unités avec Pint, montants, durées) ;
12. normalisation ;
13. concepts du schéma ;
14. ambiguïtés ;
15. contexte symbolique.

Toutes les positions sont affichées. L'onglet montre aussi les interprétations concurrentes (groupes), les corrections (à accepter ou rejeter), et les arcs de dépendances spaCy dessinés en D3.

### Sémantique

- **Éditeur UML en D3.** Il couvre les entités, les attributs, les types, PK/FK/unique/nullable, les associations avec cardinalités, rôles et synonymes, les descriptions, les unités et les types sémantiques. On peut déplacer les entités et obtenir une disposition automatique.
- **Schémas.** L'onglet gère plusieurs schémas, chacun avec sa base SQLite : création, renommage, suppression, import et export JSON. Le schéma actif est partagé par les quatre onglets.
- **Migrations.** Le schéma devient des métadonnées SQLAlchemy, puis un diff Alembic (opérations, `upgrade()` / `downgrade()`, SQL). Les migrations destructives demandent une confirmation. Le schéma inverse est obtenu par réflexion de la base.
- **Données** (l'ancien Data Explorer) : pagination serveur, tri, filtre, édition en ligne, ajout et suppression de lignes, génération Faker, réinitialisation, import et export JSON / CSV / SQLite, console SQL en lecture seule.
- **Recherche sémantique.** Elle combine cinq signaux, chacun affiché avec son score réel :
  - lexical (nom et libellé) ;
  - synonymes (alias, rôles d'association) ;
  - orthographique (RapidFuzz) ;
  - embedding (encodeur interchangeable : `none`, `char_ngrams`, `sentence_transformers`, `liquid`) ;
  - structure du graphe UML (distance aux tables déjà reconnues).

  Le score est la moyenne pondérée des composantes **disponibles** ; une composante sans valeur est affichée « – », jamais estimée. Le rôle d'une association qualifie aussi l'attribut qui porte la clé étrangère. La recherche distingue ainsi acheteur / vendeur, date de commande / date de livraison et montant estimé / montant réel (`tests/test_endpoints.py`).

### Décision

- **Éditeur de grammaire.** Il compile à la volée et affiche les diagnostics dans la marge.
- **Graphes D3.** Le graphe statique montre les dépendances grammaticales. Le réseau dynamique des actions montre le nœud en cours, les actions autorisées et l'action choisie. Les actions interdites et leurs raisons apparaissent dans la trajectoire.
- **Modèles interchangeables** : Random, Weighted, Heuristic, **Liquid / CamemBERT** (lecteur gelé + tête de choix apprise, voir ci-dessous), Manual (dérivation pas à pas, avec les facteurs de l'heuristique) et Neural (seulement s'il existe un modèle entraîné : aucun réseau non entraîné n'est proposé).
- **Génération.** Elle peut être libre, conditionnée par une question ou manuelle. Chaque décision affiche ses candidats et leurs probabilités. L'onglet montre l'arbre de dérivation et l'AST (D3), la compilation SQL, l'exécution et l'export des trajectoires (JSON / JSONL, marquées `ground_truth: false`). « Répondre » exécute le pipeline complet et rejoue la trajectoire retenue.
- **Modèles & benchmark.**
  - Entraînement d'une politique à pointeur (MLP, GRU, LSTM, CfC, LTC, petit Transformer) sur les trajectoires de l'enseignant heuristique.
  - Estimateur de taille (tête de décision, plus encodeur Liquid LFM2.5 230M / 350M).
  - **Decision Playground**, expériences A–H : heuristique, LightGBM, puis encodeur Liquid combiné avec MLP, GRU, LSTM, CfC, LTC et Transformer. Elles mesurent l'exactitude des choix (teacher forcing), l'AST et le SQL en génération libre (validation, schéma inédit, AST plus profonds), les paramètres, la latence CPU par décision et par question, la mémoire et l'énergie (RAPL si disponible, sinon temps CPU).
  - Benchmark externe et import des domaines du corpus dans l'espace de travail.

### Chat

- **Barre latérale.** Elle contient l'historique persistant (renommage, suppression), le bouton « nouvelle conversation », et les sélecteurs de schéma, de modèle de décision, de modèle entraîné et d'encodeur sémantique.
- **Contenu d'une réponse :**
  - le statut ;
  - la reformulation construite depuis l'AST ;
  - la valeur ou le tableau de résultats (pagination, tri, nombre de lignes, export CSV) ;
  - le programme, au choix en DSL, en SQL (avec les paramètres et la version aux valeurs incluses) ou en AST JSON ;
  - les avertissements et la question de clarification ;
  - une section technique repliable : étapes et durées, éléments compris, couverture de la question, recherche sémantique, décisions avec alternatives et probabilités, grammaires essayées, contexte symbolique ;
  - des liens qui ouvrent la même question dans les autres onglets (`?q=`).
- **Présentation.** Le Markdown est rendu de façon sûre (échappé d'abord). Les blocs de code ont une coloration et un bouton « Copier ». Un indicateur de chargement s'affiche pendant le calcul et les erreurs sont visibles.

### Benchmark

Campagnes Text-to-SQL sur des jeux officiels (Spider dev pour l'instant), évaluées par l'évaluateur officiel
(EX, EM ; TS quand les bases distillées sont disponibles). Moteurs interchangeables : règles, aléatoire, embeddings,
LLM local à logits masqués, beam search, énergie (JEPA), hybride, et baselines LLM → SQL libre ou contraint par
grammaire. Résumé par difficulté / couverture DSL / base, taxonomie des erreurs, comparaison de runs (gains et
régressions), inspection d'un exemple (première divergence avec la trajectoire de référence), export JSON / CSV.
Seuls des runs réellement exécutés sont affichés. Détails : [docs/BENCHMARK.md](docs/BENCHMARK.md), journal :
[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md), décisions : [docs/DECISIONS.md](docs/DECISIONS.md).

```bash
scripts/fetch_spider.sh && pip install -r requirements-bench.txt
python -m app.benchmarks.runner --engine heuristic --oracle --run-id mon-run
```

## Architecture

```
app/
  config.py                 configuration centralisée (GP_*)
  services.py               espace de travail multi-schémas, point d'entrée answer_question
  main.py                   FastAPI : /syntax /semantics /decision /chat + routeurs /api/*
  persistence.py            magasin de documents SQLite (grammaires, schémas, conversations, réglages)
  core/
    parser.py compiler.py validation.py grammar.py   grammaire contextuelle (Lark), analyses statiques
    transition.py generator.py nodes.py              moteur de transitions sans état, masquage, retours arrière
    providers/                                       Symbol Providers : schema, relational, input, database
    decision/                                        modèles (random, weighted, heuristic, liquid, manual, neural),
                                                     features, dataset, neural (pointeur), tabular (LightGBM),
                                                     benchmark A–H, estimator, jobs, reader (+ reader_train)
    nlp/                                             pipeline NLP en 15 étapes, extracteurs, liaison au schéma
    semantics/                                       encodeurs de texte, recherche sémantique multi-signaux
    pipeline.py                                      pipeline commun question -> réponse
  relational/plan.py explain.py                      plan relationnel typé, DSL et reformulation
  compilers/                                         SQL (SQLGlot, paramètres nommés), arithmétique
  schema/                                            modèle de schéma, exemples, migrations Alembic, Faker
  db/                                                base d'expérimentation, exécution en lecture seule
  benchmarks/                                        corpus externe (conversion des schémas) et évaluation
  api/                                               routeurs : grammar, transition, generation, nlp, schema,
                                                     data, semantics, decision, chat, store
  templates/ static/                                 base.html + 4 pages ; common.js + un module par onglet
examples/                                            grammaires (.bnf) ; relational_input.bnf est la grammaire des questions
tests/                                               pytest
```

### Grammaire contextuelle (extrait de `examples/relational_input.bnf`)

```bnf
@start Query
@drop "(" ")" "," "SCAN" "FILTER" ...           # terminaux absents de l'AST
@collapse Query Body Source Pred                # nœuds remplacés par leurs enfants dans l'AST
Body ::= Source(s) [4] | "SUMMARY" "(" Source(s) "," Agg(s) ")" [3] -> Summary
Rel(?s) ::= "SCAN" "(" @input.tables as t where unused() ")" @relational.scan(t) as s -> Scan
Cmp(s) ::= @input.comparators as op where unused() "(" @input.comparable_columns(s) as a ","
           @input.values(type(a)) as v where compatible(a) where after(op) where unused() ")" -> Compare
```

Le langage comprend les éléments suivants :

- symboles dynamiques `@fournisseur.chemin(args)` liés par `as v` ;
- contraintes `where …` ;
- paramètres de sortie `?s` ;
- poids `[n]` ;
- étiquettes AST `-> Label`.

Le moteur ne propose une action que si la dérivation peut encore se terminer dans les limites. Il détecte aussi les fournisseurs vides et applique les contraintes avant de soumettre les actions au modèle : un modèle ne peut pas produire d'action invalide.

### Modèle de décision à lecteur interchangeable (`core/decision/reader.py`)

La pipeline est : **texte français → analyse et liaison au schéma → état du graphe de transitions →
choix neuronal parmi les actions autorisées → DSL / AST typé → validation → SQL paramétré → SQLite**.
Le moteur définit les actions légales ; le modèle apprend leur pertinence. Les contraintes de types,
les relations du schéma et la compilation restent symboliques.

Cette implémentation reprend le principe des choix typés de [Laya](https://github.com/nandhakishorm/laya)
et de [Jev](https://typesafe.ai/blog/dont-call-it-a-decision-model). Elle n'utilise ni leurs poids ni leurs API.
Un encodeur de texte seul n'est pas un modèle de décision : il faut entraîner la tête sur les transitions.

| Élément | Implémentation |
|---|---|
| Lecteurs | Profils dans `backbones.py` : `liquid` (LFM2.5-Encoder-230M) et `camembert` (almanach/camembert-base). Dépôt, révision, backend et longueur sont configurables. |
| Chargement | Liquid conserve son chargement MLM spécifique ; CamemBERT utilise `AutoModel` sans code distant. Aucun téléchargement par défaut. |
| Entrées | Jetons de la question, descriptions des actions et caractéristiques de l'état / du schéma. Les règles lexicales de `facts.py` restent des caractéristiques conçues à la main, dont les poids sont appris. |
| Tête | Projection depuis la dimension réelle du lecteur, interactions question/options et MLP partagé. Softmax uniquement sur les actions autorisées, sans vocabulaire de sorties lié aux tables. |
| Supervision | `oracle.py` explore les dérivations et compare leur AST normalisé au programme attendu. Plusieurs actions correctes sont apprises ensemble par `-log P(actions correctes)`. Un budget épuisé entraîne le rejet de l'exemple. |
| Partitions | Groupes distincts pour ajustement, arrêt anticipé, température et quantile. Le centrage ne lit que l'ajustement. Les groupes sont enregistrés avec le modèle. |
| Abstention | Ensemble vide ou multiple → `partial` et demande de clarification. Un échantillon trop petit pour le rang conforme conserve toutes les options. |
| Persistance | Checkpoints distincts `liquid_reader.pt` / `camembert_reader.pt`, avec révision résolue, backend et troncature. Les anciens checkpoints Liquid restent lisibles. |

Pour entraîner puis sélectionner CamemBERT dans les onglets Chat / Décision ou avec `model="camembert"` :

```bash
pip install -r requirements-ml.txt
pip install 'transformers>=5.0' sentencepiece
python -m app.core.decision.reader_train --reader camembert --allow-download --reference-date 2026-12-02
# Même supervision et même tête pour comparer Liquid :
python -m app.core.decision.reader_train --reader liquid --reference-date 2026-12-02
```

`--revision`, `--backend`, `--max-length`, `--out`, `--seed` et `--ablate-reader` permettent de fixer
l'expérience. Pour un dépôt personnalisé, fournir `--out` ; `load_bundle(path)` le recharge ensuite.
Le chat conserve son défaut heuristique tant qu'un lecteur entraîné n'est pas sélectionné explicitement.
L'entraînement depuis le formulaire des politiques MLP/GRU/CfC reste une expérience séparée d'imitation
heuristique ; la commande ci-dessus utilise l'oracle.

[CamemBERT-base](https://huggingface.co/almanach/camembert-base) est spécialisé en français (110 M paramètres).
[LFM2.5-Encoder-230M](https://huggingface.co/LiquidAI/LFM2.5-Encoder-230M) est multilingue, français inclus
(environ 230 M). CamemBERT est donc une base de comparaison plus petite en nombre de paramètres,
avec une première comparaison mesurée ci-dessous. Les critères de comparaison sur les mêmes partitions sont :
exactitude SQL, taux de réponses fausses acceptées, abstention, latence p50/p95 et mémoire.

**Limites statistiques :** les décisions d'une même question sont corrélées et les états rencontrés en
inférence peuvent différer de ceux de l'oracle. Le seuil calculé ne garantit pas 99 % de requêtes SQL
correctes. Les nouveaux domaines et formulations nécessitent une évaluation indépendante.

### Comparaison mesurée après entraînement par oracle (2026-12-02)

CamemBERT est téléchargé et entraîné : `data/models/camembert_reader.pt`, lecteur gelé
`almanach/camembert-base` à la révision `a75967561c78f2aa81cc41045378d3b4ee25af9e`.
La tête comporte 127 777 paramètres ; l'encodeur conserve ses 110 621 952 paramètres préentraînés.
Choisir **CamemBERTReaderDecisionModel** dans Chat / Décision, ou envoyer `model="camembert"` à l'API.

Les deux têtes ont été entraînées avec la même graine et les mêmes partitions : 571 questions / 3 998 décisions
pour l'ajustement, 121 / 876 pour l'arrêt anticipé, 87 / 698 pour la température, 108 / 686 pour le quantile.
L'oracle avait accepté 927 questions sur 966 ; 40 doublons textuels de calibration ont été retirés de
l'entraînement. Les familles partageant une formulation restent ensemble lors du découpage train/dev.
Aucun poids ni seuil n'a été retouché après examen du test.

| Mesure | CamemBERT | Liquid réentraîné |
|---|---:|---:|
| Exactitude des choix en validation | 98,52 % | 99,20 % |
| Résultats SQL exacts, test synthétique | 108/108 | 108/108 |
| AST exacts normalisés, test | 108/108 | 108/108 |
| Réponses acceptées (`answered`) | 70/108 | 73/108 |
| Réponses partielles | 38/108 | 35/108 |
| Réponses fausses acceptées | 0 | 0 |
| Latence CPU p50 / p95 | 86,5 / 231,1 ms | 376,0 / 672,9 ms |
| Pic RSS du processus complet | 1 196 Mo | 1 479,7 Mo |
| Questions supplémentaires, résultat SQL exact | 8/10 | 7/10 |

Protocole : CPU, 4 threads PyTorch, longueur maximale 128, une trajectoire gloutonne et six tirages,
puis sélection et garde-fous du pipeline commun. Les modèles sont chargés avant la mesure ; les caches
sont ceux de l'application. Un seul entraînement par encodeur : ces mesures ne démontrent pas une
supériorité générale. Le corpus de test est synthétique et avait historiquement servi à concevoir des
règles du moteur symbolique ; il n'est pas une évaluation indépendante de l'ensemble du système.

Sur les questions supplémentaires, CamemBERT oublie deux filtres booléens « en stock » ; les deux
réponses restent `partial`. Il produit aussi des `COUNT(id)` corrects que le garde-fou de colonne
non demandée classe inutilement comme partiels. Les deux questions hors périmètre restent non fiables.
Les résultats `partial` ne sont donc pas tous des abstentions du modèle neuronal.
La référence heuristique existante réussit 108/108 questions du test et 10/10 questions supplémentaires,
mais ses règles ont été historiquement ajustées sur ces familles de questions. Les lecteurs appris ne
la dépassent donc pas sur cette vérification ; leur intérêt ici est le choix appris et mesurable des transitions.

Mesures détaillées et protocole : `data/experiments/camembert/comparison.json`,
`evaluation_camembert.json`, `evaluation_liquid.json`, `training.json` et `training_liquid.json`.
La tête Liquid de comparaison est dans `data/experiments/camembert/liquid_oracle.pt` : l'ancien
`data/models/liquid_reader.pt` reste inchangé et conserve ses résultats historiques.

**Résultats historiques de l'ancien entraînement par imitation heuristique** : les chiffres ci-dessous
ne valident ni la supervision actuelle par oracle, ni CamemBERT.

| Mesure (2026-12-02, CPU) | Heuristic | Liquid | Liquid sans lecteur (ablation) |
|---|---|---|---|
| Exactitude des choix, calibration (848 décisions) | — | 99,2 % | 98,9 % |
| ECE après température | — | 0,005 | 0,016 |
| Décisions à ensemble conforme singleton | — | 100 % | 96,0 % |
| Corpus, résultat exact (324) | 100 % | 100 % | 100 % |
| Corpus, `answered` | 100 % | 100 % | 81,5 % (60 abstentions justes) |
| Corpus, test seul (108, domaines `maintenance` et `assurance` jamais vus) | 100 % | 100 % | — |
| Réponses `answered` fausses | 0 | 0 | 0 |
| 50 questions libres (schéma `ecommerce`) : `answered` | 35 | 33 (31 identiques, 2 équivalentes) | non mesuré |
| Latence par question (p50 / p95) | 25 / 39 ms | 118 / 342 ms | — |
| Mémoire supplémentaire | — | ≈ 1 Go (lecteur en float32) | — |

Lecture : avec le lecteur, la tête sépare mieux les options (ensembles conformes toujours singletons, calibration plus
fine) ; sans lui, les choix restent souvent justes mais trop peu sûrs, et le modèle s'abstient à raison sur 18,5 % des
questions. Premier entraînement sur le corpus seul : 75,9 % sur le test et un modèle qui projetait toujours une colonne
et ne regroupait jamais sur les questions libres (aucun GroupBy, Or ni arithmétique dans le corpus). Ce décalage de
distribution a motivé les données synthétiques. Sur les questions libres, les deux régressions restantes par rapport à
l'heuristique (« l'âge moyen des clients *de Paris* », « la somme des prix des produits *en stock* ») oublient le filtre
sous l'agrégat : elles sont `partial`, pas fausses.

## Mesures (benchmark externe)

Le corpus `neurosymbolic_benchmark/` compte 6 domaines et 324 questions réparties en train, validation et test, avec quatre variantes : directe, paraphrase, alternative et fautes de frappe. Chaque question est exécutée de bout en bout par le pipeline commun et comparée à la requête de référence. Commande : onglet Décision, « Modèles & benchmark », ou `CorpusEvaluator`.

Mesures du 2026-12-02 (date de référence 2026-12-02, processeur seul, une exécution) :

| Mesure | Heuristic | Random (référence non conditionnée) |
|---|---|---|
| Résultat exact (même multiensemble de lignes que la requête de référence) | **100 %** (324) | 11,1 % |
| AST exact (après normalisation documentée `normalize_ast`) | 100 % | 11,1 % |
| Statut `answered` | 100 % (324) | 0 % (324 × `unreliable`) |
| Réponses `answered` mais fausses | **0** | — |
| Valeurs extraites et normalisées | 100 % | 100 % |
| Correction orthographique (variante typo) | 100 % | 100 % |
| Liaison au schéma (rappel / précision, références nommables) | 0,98 / 1,00 | 0,98 / 1,00 |
| Navigation UML (jointures attendues) | 100 % | 0 % |
| Sondes sémantiques (top-1 / MRR, sans embedding) | 1,00 / 1,00 (66 sondes ; 42 cibles hors schéma ignorées) | — |
| Latence par question (p50 / p95) | 25 ms / 39 ms | 13 ms / 16 ms |
| Mémoire max du processus | 659 Mo | |

**À lire avec prudence : ces 100 % ne mesurent pas une généralisation.** Les correctifs qui les ont produits (voir
ci-dessous) ont été conçus en examinant les échecs de ce même corpus, toutes partitions confondues : le corpus a
servi de jeu de mise au point, il n'est plus un jeu de test indépendant. Il est en outre synthétique et templatisé
(9 intentions × 4 variantes × 6 domaines). Avant ces correctifs, la même évaluation donnait 87,7 % de résultats
exacts, 81,5 % de `answered` et 16 réponses `answered` fausses.

Correctifs issus de l'analyse des échecs :

| Cause | Exemple | Correctif |
|---|---|---|
| Faute sur un mois corrigée vers un mot plus fréquent | « novmbre » → « nombre » (alias métier) : la période devenait l'année entière | vocabulaire fermé des mois prioritaire (`correction.py`, `_priority`) |
| Forme fléchie absente du dictionnaire « corrigée » | « liés » → « lits » / « lines » | une flexion d'un mot attesté (« lier ») n'est jamais corrigée |
| Valeur de la base préférée à un mot courant plus proche | « Afiche » → « Alice » au lieu de « Affiche » | une valeur de la base ne gagne qu’à distance égale ; un terme du schéma garde la priorité (« comand » → « commande », pas « romand ») |
| Mot-outil de 3 lettres non corrigé | « Qel » | correction vers un mot-outil de même initiale seulement |
| Faux nom propre spaCy | « ville de » (ENTITY) devenait une valeur de statut | une suite de mots courants en minuscules n'est pas une entité |
| Motif « avec X dans leur nom » | la valeur précède l'opérateur | l'opérateur CONTAINS porte sur « avec/ayant » |
| Mesure : ordre des jointures | AST différent, même résultat | jointures internes comparées comme {tables, conditions} |
| Mesure : clés de jointure dans le rappel de liaison | `orders.customer_id` n'est jamais nommé | rappel calculé sur les références nommables ; un rôle nomme ses tables |

### Questions libres (hors corpus)

Pour sortir du gabarit du corpus, 50 questions écrites à la main sur le schéma `ecommerce` (comptages, booléens,
négations, « ou », « entre … et … », regroupements, superlatifs, valeurs inconnues…) ont été passées au pipeline. Elles
ont révélé des réponses fausses présentées comme fiables, corrigées depuis :

- négation ignorée (« produits qui *ne sont pas* en stock ») ; attribut booléen compté au lieu d'être filtré ;
- « montant total » lu comme la colonne `total` au lieu d'une somme ; « quantité totale » sommée sur la mauvaise table ;
- « Lyon *ou* Paris » traduit par `And` ; « Paris » rapproché de « prix » par similarité ;
- « par client » sans regroupement ; colonne agrégée ou affichée choisie sans être nommée (« le plus cher » → max du poids) ;
- « entre 30 et 40 ans » qui faisait échouer la compilation.

État final sur ces 50 questions : 35 `answered` (toutes vérifiées justes à la main), 14 `partial`, 1 `failed`
(« Quel temps fait-il ? »). Mêmes réserves : ces questions ont servi à concevoir les correctifs. Elles sont reprises
dans `tests/test_pipeline.py`.

L'exactitude des décisions n'est **pas mesurée** sur ce corpus (pas de trajectoires de référence) ; le Decision Playground mesure l'exactitude des choix par rapport à l'enseignant heuristique.

## Limites connues

- **Réponses fausses marquées `answered`.** Le statut `answered` repose sur des garde-fous explicites (`core/pipeline.py`, `semantic_gaps`) : chaque information de la question est utilisée (valeurs, périodes, opérateurs, agrégats, rôles, attributs, tables) ; aucune colonne agrégée, affichée ou filtrée n'est choisie sans être nommée quand plusieurs conviendraient ; une négation, un « ou » et un « par X » sont traduits ; une égalité exacte sur une valeur inconnue de la base qui ne renvoie rien est signalée. Ces règles réduisent les faux « fiables » sans les éliminer : une question hors de ce que les règles savent voir peut encore recevoir une réponse fausse marquée `answered`. À l'inverse, des réponses justes restent `partial` (« Quels clients ont passé une commande de plus de 500 euros ? » affiche une colonne non demandée).
- **Non pris en charge par la grammaire de questions.** Tri et limite sont pris en charge depuis H1 (superlatifs, ordre explicite, « top N » ; un tri dont la colonne n'est pas nommée reste `partial`), et le classement de groupes par nombre de lignes (« la ville qui a le plus de vols ») depuis H3. Restent hors grammaire : sous-requêtes (« supérieur à la moyenne »), valeurs traduites (« annulées » ≠ `cancelled` dans la base), regroupement par une table (« nombre de clients par ville » via une jointure), HAVING, COUNT(DISTINCT), INTERSECT / EXCEPT. Ces questions sont `partial` ou `failed`, jamais `answered`.
- **NULL.** Une condition niée (`<>`, booléen faux) exclut les valeurs inconnues, comme en SQL ; la réponse l'indique.
- **Pas de trajectoires gold.** Le corpus ne fournit pas de séquence de décisions de référence, qui dépendrait de l'ordre des actions du moteur. L'exactitude des décisions est donc déclarée « non mesurable » sur le corpus externe. Les politiques du Decision Playground imitent l'**enseignant heuristique**. Le lecteur entraîné par `reader_train` utilise désormais les ensembles de transitions reconstruits depuis les AST attendus par l'oracle ; la qualité dépend de ces annotations et de la couverture de la grammaire.
- **Heuristique écrite à la main.** Les splits train, validation et test ne diffèrent que par les domaines. La généralisation mesurée porte sur de nouveaux noms de schémas, pas sur de nouvelles structures. Le corpus est synthétique et templatisé.
- **Liaison au schéma.** Le rappel (0,98) n'atteint pas 1 parce qu'une table de liaison traversée sans être nommée (`order_items` dans « les produits associés aux commandes ») compte comme manquée.
- **Embeddings.** `transformers` et `sentence-transformers` ne sont pas installés par défaut. Les encodeurs Liquid AI et Sentence Transformers sont alors signalés indisponibles et ne sont jamais remplacés en silence. Dans le Decision Playground, un repli sur l'encodeur à hachage est indiqué expérience par expérience. Les sondes sémantiques du corpus (top-1 = 1,0) sont mesurées sans embedding : elles reposent sur les synonymes et la structure, pas sur une compréhension sémantique.
- **Non implémenté.** GNN, MLflow et export ONNX, mentionnés comme extensions possibles. La comparaison MLP / GRU / LSTM / CfC / LTC / Transformer est faite sur de petites données synthétiques avec une seule graine : les écarts ne sont pas significatifs et la supériorité d'une architecture reste à démontrer.
- **Lecteurs neuronaux.** Les tailles nominales ne mesurent pas la latence. Les anciens résultats Liquid proviennent de l'imitation heuristique ; une première comparaison des lecteurs supervisés par oracle figure ci-dessus ; elle reste limitée au corpus et à une seule graine. La calibration par décision n'est pas une garantie de correction SQL de bout en bout. Les checkpoints manquants sont signalés sans repli heuristique.
- **Sortie spaCy.** La NER de `fr_core_news_sm` étiquette parfois des verbes en tête de phrase (« Affiche : PER »). C'est la sortie brute du modèle, affichée telle quelle.
- **Tâches longues.** L'entraînement et les benchmarks tournent dans des threads du processus serveur. Leur historique n'est pas persistant (seuls les modèles neuronaux entraînés sont sauvegardés dans `data/models/`).
