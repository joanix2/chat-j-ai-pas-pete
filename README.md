# Neuro-Symbolic Playground

Moteur neuro-symbolique local : **question en langage naturel → programme symbolique (AST / DSL) → SQL → SQLite**.

Aucun modèle génératif ne rédige la réponse. La question est analysée (NLP local). Ses éléments sont reliés au schéma métier. Un modèle de décision choisit pas à pas parmi les seules actions qu'une grammaire contextuelle autorise. L'AST obtenu est validé, compilé en SQL, puis exécuté en lecture seule. La reformulation, le DSL et le SQL affichés sont des rendus déterministes de cet AST. Les résultats viennent de l'exécution.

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
  - `partial` : programme exécuté, mais une information de la question est ignorée, ou un nom, adjectif ou participe n'a aucune interprétation (« livrées ») ;
  - `unreliable` : modèle non conditionné par la question (Random, Weighted, Manual). Le programme est une exploration de la grammaire, pas une réponse ;
  - `failed` : aucun programme valide. La réponse expose ce qui a été compris, les ambiguïtés et une question de clarification. Aucun résultat n'est inventé.
- **Exécution.** Elle se fait en lecture seule : connexion `mode=ro`, `PRAGMA query_only`, autorisateur SQLite (SELECT seulement), délai maximal, nombre de lignes borné et paramètres liés.
- **`BetweenDates(colonne, début, fin)`.** L'intervalle est semi-ouvert, **début inclus, fin exclue** (`début <= colonne < fin`), et compilé en `col >= :p1 AND col < :p2`. Par exemple, « du 1 au 30 novembre 2026 » donne `BetweenDates(col, "2026-11-01", "2026-12-01")`. `Between` garde les bornes incluses de SQL.

## Les quatre onglets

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
- **Modèles interchangeables** : Random, Weighted, Heuristic, Manual (dérivation pas à pas, avec les facteurs de l'heuristique) et Neural (seulement s'il existe un modèle entraîné : aucun réseau non entraîné n'est proposé).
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
    decision/                                        modèles (random, weighted, heuristic, manual, neural),
                                                     features, dataset, neural (pointeur), tabular (LightGBM),
                                                     benchmark A–H, estimator, jobs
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

## Mesures (benchmark externe)

Le corpus `neurosymbolic_benchmark/` compte 6 domaines et 324 questions réparties en train, validation et test, avec quatre variantes : directe, paraphrase, alternative et fautes de frappe. Chaque question est exécutée de bout en bout par le pipeline commun et comparée à la requête de référence. Commande : onglet Décision, « Modèles & benchmark », ou `CorpusEvaluator`.

Mesures du 2026-12-02 (date de référence 2026-12-02, processeur seul, une exécution) :

| Mesure | Heuristic | Random (référence non conditionnée) |
|---|---|---|
| Résultat exact (même multiensemble de lignes que la requête de référence) | **87,7 %** | 11,1 % |
| AST exact (après normalisation documentée `normalize_ast`) | 76,5 % | 11,1 % |
| Statut `answered` | 81,5 % (264) | 0 % (324 × `unreliable`) |
| Réponses `answered` mais fausses | **16 / 264 (6 %)** | — |
| Valeurs extraites et normalisées | 94,4 % | 94,4 % |
| Correction orthographique (variante typo) | 92,6 % | 92,6 % |
| Liaison au schéma (rappel / précision) | 0,65 / 1,00 | 0,65 / 1,00 |
| Navigation UML (jointures attendues) | 100 % | 0 % |
| Sondes sémantiques (top-1 / MRR, sans embedding) | 1,00 / 1,00 (66 sondes ; 42 cibles hors schéma ignorées) | — |
| Latence par question (p50 / p95) | 24 ms / 37 ms | 12 ms / 15 ms |
| Mémoire max du processus | 659 Mo | |

Exactitude des résultats (heuristique) par intention et par variante :

| Intention | Résultat exact | Intention | Résultat exact |
|---|---|---|---|
| count | 100 % | threshold | 100 % |
| bridge | 100 % (AST différent : ordre des jointures) | average | 88,9 % |
| join_secondary | 88,9 % | date_primary / date_secondary | 83,3 % |
| join_primary | 77,8 % | like | 66,7 % |

| Variante | directe | alternative | paraphrase | fautes de frappe |
|---|---|---|---|---|
| Résultat exact | 100 % | 100 % | 77,8 % | 82,7 % |

L'exactitude des décisions n'est **pas mesurée** sur ce corpus (pas de trajectoires de référence) ; le Decision Playground mesure l'exactitude des choix par rapport à l'enseignant heuristique.

## Limites connues

- **Réponses fausses marquées `answered`.** Une partie des réponses marquées `answered` sont fausses (voir le tableau). Ce sont surtout des jointures mal orientées (`join_primary`) et des moyennes sur une mauvaise colonne. La couverture de la question réduit ce cas sans l'éliminer. À l'inverse, des réponses correctes restent `partial` quand un mot n'est pas interprété.
- **Pas de trajectoires gold.** Le corpus ne fournit pas de séquence de décisions de référence, qui dépendrait de l'ordre des actions du moteur. L'exactitude des décisions est donc déclarée « non mesurable » sur le corpus externe. Les politiques apprises sont entraînées et évaluées contre l'**enseignant heuristique** : leur score mesure la fidélité à l'enseignant, pas une vérité terrain.
- **Heuristique écrite à la main.** Les splits train, validation et test ne diffèrent que par les domaines. La généralisation mesurée porte sur de nouveaux noms de schémas, pas sur de nouvelles structures. Le corpus est synthétique et templatisé.
- **Navigation UML.** L'ordre des jointures diffère parfois de la référence alors que le résultat est identique (intention `bridge` : résultat exact, AST différent). La liaison au schéma a une précision de 1,0 mais un rappel de 0,65 : beaucoup de mentions indirectes ne sont pas reliées.
- **Recherche par motif (`like`).** Les formulations libres (« avec Martin dans leur nom ») restent fragiles.
- **Embeddings.** `transformers` et `sentence-transformers` ne sont pas installés par défaut. Les encodeurs Liquid AI et Sentence Transformers sont alors signalés indisponibles et ne sont jamais remplacés en silence. Dans le Decision Playground, un repli sur l'encodeur à hachage est indiqué expérience par expérience. Les sondes sémantiques du corpus (top-1 = 1,0) sont mesurées sans embedding : elles reposent sur les synonymes et la structure, pas sur une compréhension sémantique.
- **Non implémenté.** GNN, MLflow et export ONNX, mentionnés comme extensions possibles. La comparaison MLP / GRU / LSTM / CfC / LTC / Transformer est faite sur de petites données synthétiques avec une seule graine : les écarts ne sont pas significatifs et la supériorité d'une architecture reste à démontrer.
- **Encodeurs Liquid AI.** Les tailles des encodeurs LFM2.5 dans l'estimateur sont les tailles nominales des modèles (230M / 350M), pas une mesure.
- **Sortie spaCy.** La NER de `fr_core_news_sm` étiquette parfois des verbes en tête de phrase (« Affiche : PER »). C'est la sortie brute du modèle, affichée telle quelle.
- **Tâches longues.** L'entraînement et les benchmarks tournent dans des threads du processus serveur. Leur historique n'est pas persistant (seuls les modèles neuronaux entraînés sont sauvegardés dans `data/models/`).
