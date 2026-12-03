# Réseau liquide conditionné par le schéma : modèle de décision `liquidnet`

## Contexte

La tête actuelle (`reader_liquid` : encodeur LFM2.5-230M gelé + `ReaderHead`) fait 28,5 % sur Spider dev, moins que
les règles (34,4 % après H4–H6), et coûte ~270 ms par question. Diagnostic : l'encodeur lit la question **sans le
schéma**, et chaque option (« colonne → Name ») sans sa base ; la tête confond colonne affichée et colonne filtrée.

Idée retenue (choix de l'utilisateur) : un **réseau liquide** (cellule CfC, Hasani et al.) dont la **dynamique est
réglée par le schéma UML**, et qui ne reçoit **que la question** en entrée. Le schéma est encodé une fois par base ;
la grammaire garde la validité ; le réseau ne fait que trancher entre options autorisées. Cible : < 1 ms de décision
par question, sans entraînement par domaine.

Comme 1 250 questions étiquetées ne suffisent pas à apprendre une langue, le réseau ne lit pas des mots bruts : il
reçoit des **embeddings de mots statiques** (table d'entrée d'un modèle déjà téléchargé, sans passe transformer) et
les **liens symboliques déjà calculés** (« ce mot désigne `teacher.Age` », « ce nombre est une valeur »). Il apprend à
combiner ces signaux selon la structure de la base.

## Architecture

1. **Encodeur du schéma** (une fois par base, mis en cache) : graphe UML — nœuds tables et colonnes ; traits : nom
   (moyenne des embeddings statiques des mots du nom et des alias), type, PK/FK, profil de contenu
   (`app/db/profiles.py` : numérique, texte numérique, nombre de valeurs distinctes) ; arêtes colonne→table et
   associations (avec `kind` : un-à-un, un-à-plusieurs). Deux tours de passage de messages → vecteur `h_v` par nœud
   et résumé `g` du schéma.
2. **Hyper-réseau** : `g` → modulation FiLM (gain, décalage) de la projection d'entrée de la cellule CfC et de ses
   constantes de temps. Même question, schéma différent → dynamique différente.
3. **Cellule CfC** (implémentée dans le dépôt, ~40 lignes PyTorch, pas de nouvelle dépendance) sur les jetons de la
   question. Entrée par jeton : embedding statique ⊕ type du candidat qui couvre le jeton (ATTRIBUTE, TABLE, valeur,
   agrégat, tri, comparateur…) ⊕ `h_v` du nœud lié s'il y en a un. Sorties : états par jeton + état final.
4. **Choix** à chaque transition : option = `h_v` (table / colonne) ou embedding appris de la production (la
   grammaire est fixe d'une base à l'autre) ; score = MLP(attention des états de la question vers l'option ⊕ état
   final ⊕ option ⊕ traits symboliques existants `StepFeatures`). Softmax sur les options autorisées ; calibration
   (température, ensemble conforme, abstention) identique à `ReaderHead`.

## Données

Les étiquettes existantes (`data/models/spider/items_train3000_seed0.pkl`) ne gardent que le texte des options. Il
faut **ré-collecter** sur Spider train avec le code actuel (H4–H6, plus d'exemples atteignables) en conservant en
plus : identifiant de l'option (cible `Table.col` / table / libellé de production), candidats de la question avec
leurs positions et cibles, `db_id`. 3 000 questions, ~2 h en arrière-plan ; bases de dev jamais vues ; séparation
entraînement / calibration par base (`split_groups`, existant).

## Fichiers

- **Nouveau `app/core/decision/liquidnet.py`** : `StaticEmbeddings` (table d'entrée de
  `paraphrase-multilingual-MiniLM-L12-v2`, déjà en cache local, fr/en), `SchemaGraphEncoder`, `CfCCell`,
  `LiquidDecisionNet`, `LiquidNetDecisionModel(DecisionModel)` (mêmes méthodes que `ReaderDecisionModel` :
  `distribution`, `select`, `abstentions`), sauvegarde / chargement du paquet (poids + calibration + méta).
- **`app/core/decision/reader_train.py`** : `collect_spider` enrichi (cibles des options, candidats, `db_id`) ;
  nouvelle cible `--model liquidnet` réutilisant `split_groups`, `fit_temperature`, `conformal_qhat` de
  `reader.py`.
- **`app/core/decision/factory.py`** : nom `liquidnet` (+ `MODEL_INFO`), combinaison avec les règles via
  `ProductDecisionModel` existant (`rules_weight`).
- **`app/benchmarks/engines.py`** : moteurs `liquidnet` et `rules_liquidnet`.
- **`tests/test_benchmark_platform.py`** : formes et cache de l'encodeur de schéma ; deux schémas différents donnent
  des distributions différentes pour la même question ; aller-retour sauvegarde / chargement ; décision < 1 ms.
- **Docs** : `docs/EXPERIMENTS.md` (résultats), `docs/DECISIONS.md` (décision 11 : réseau liquide conditionné par
  l'UML), `docs/BENCHMARK.md` (tableau des moteurs).

## Étapes

1. Ré-collecte des étiquettes sur Spider train (arrière-plan, pendant l'implémentation).
2. `liquidnet.py` + tests (sur un petit schéma synthétique).
3. Entraînement (minutes sur CPU) ; hyperparamètres choisis sur les bases de calibration de train, jamais sur dev.
4. Mesure Spider dev complet depuis un instantané : `liquidnet`, `rules_liquidnet`, comparés à `h6-dev-heuristic`
   (34,4 %) et `p3-dev-reader-liquid-spider` (28,5 %) ; latence au repos.
5. **Ablation** qui teste l'idée elle-même : même réseau sans conditionnement par le schéma (FiLM désactivé, `h_v`
   remplacés par le seul nom) ; le gain doit venir du schéma, sinon c'est un résultat négatif à consigner.

## Vérification

- `pytest -q` (168 tests existants + nouveaux).
- Exactitude de choix sur les bases de calibration de train (à comparer aux 86,4 % de la tête Liquid actuelle).
- Runs Spider dev : EX officielle, précision des `answered`, latence p50 / p95 / p99 ; gains / pertes par exemple
  contre `h6-dev-heuristic`.
