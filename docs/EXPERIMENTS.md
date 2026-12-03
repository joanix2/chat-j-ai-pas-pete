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

## Modèles de décision (lecteur gelé + tête) — premier essai, 12 questions (concert_singer)

Têtes entraînées uniquement sur le corpus interne (6 domaines, gabarits), appliquées telles quelles à Spider.

| Moteur | EX | p50 |
|---|---|---|
| heuristic | 58 % (7/12) | 38 ms |
| reader_camembert | 33 % (4/12) | 180 ms |
| reader_liquid | 25 % (3/12) | 172 ms |

Échantillon trop petit pour conclure, mais cohérent avec le décalage de distribution déjà observé : une tête
apprise sur 6 domaines templatisés ne transfère pas à des schémas variés. Latence compatible avec la cible
de 200 ms.

## Plafond du graphe — `v1-dev-heuristic-oracle` (grammaire d'origine, trajectoires de référence)

| Mesure | Valeur |
|---|---|
| Exemples dont la dénotation gold est atteignable dans le graphe | **31,1 %** (322 / 1 034) |
| non atteignables / hors budget | 644 / 68 |
| EX de l'heuristique quand c'est atteignable | 66,8 % |
| Transition accuracy de l'heuristique (décisions à ≥ 2 options, branche correcte) | 93,1 % |

**Lecture, importante pour l'hypothèse centrale.** Avec cette grammaire, un modèle de décision *parfait* ne
dépasserait pas 31 % d'EX (contre 22,9 % pour les règles). Le facteur limitant est l'**atteignabilité** : ce que
l'analyse de la question (liaison au schéma, valeurs, opérateurs) et la grammaire permettent d'exprimer. Améliorer le
modèle de décision n'a de sens qu'en même temps que l'atteignabilité ; chaque hypothèse sur la grammaire est donc
mesurée aussi par le taux d'atteignabilité.

## H2 + H3 — colonnes multiples, classement de groupes guidé par l'UML — `h23b-dev-heuristic`

*H2* : jusqu'à 4 colonnes projetées (la grammaire s'arrêtait à 2) ; une agrégation ne compte comme colonne affichée
que si elle précède l'entité ou est coordonnée à une colonne affichée (« the names … and the number of … »), et non
quand elle qualifie la ligne (« the stadium with the highest average attendance »). Avant, toute agrégation de la
question retirait une colonne.

*H3* : « the city with the most flights », « the document with the fewest paragraphs » → `GROUP BY clé ORDER BY
COUNT(*) LIMIT n`, seule la clé affichée. Nouveau nœud `RankGroups`. La clé est contrainte par les **cardinalités
du diagramme UML** (`input.group_keys`) : dans une jointure, elle appartient au côté « un » d'une association
un-à-plusieurs (on compte les lignes du côté « plusieurs ») ; les associations un-à-un sont exclues. L'extracteur
marque les superlatifs « de comptage » (most / fewest / least suivis d'un pluriel, « number of », « most
frequent »).

| Run | EX officielle | EM | `answered` : nombre / précision |
|---|---|---|---|
| `baseline-dev-heuristic-v1` | 22,9 % | 12,4 % | 220 / 56,8 % |
| `h23b-dev-heuristic` (H1 + H2 + H3) | **29,3 %** | 16,3 % | 255 / 63,1 % |

Par exemple : **69 gagnés, 3 perdus** (gains : sort_limit 58, flat 9, current 2). Pertes restantes :
- deux questions « how many cylinders does the car with the least accelerate have » : « how many » demande ici une
  colonne (`cylinders`) et non un comptage ; l'ancienne sortie n'était juste que par coïncidence ;
- « the best finishes of poker players » : « best » appartient au nom de colonne `Best_Finish` et a été lu comme un
  superlatif.

Une première version (`h23-dev-heuristic`, 29,1 %) perdait 5 exemples ; deux régressions (« … and the corresponding
number of people ») ont conduit à la règle de coordination ci-dessus. Mise au point sur ces 2 exemples seulement,
puis re-mesure complète.

Latence : p50 de 33 ms à ~70 ms, mesurée pendant que deux campagnes tournaient sur la même machine. Re-mesure
machine au repos (`rest-dev-heuristic`, même code, mêmes résultats d'exactitude) : **p50 38 ms, p95 80 ms, p99
176 ms**, dans la cible des 200 ms.

## Campagne v1 (terminée le 2026-12-03) — `scripts/campaign_v1.sh`

Système inchangé ; tous les moteurs sur Spider dev complet, puis l'effet de la taille du modèle sur un
sous-échantillon déterministe 1/5. Résultats ajoutés ici à la fin de chaque run.

Grammaire d'origine (v1) pour tous les moteurs à graphe. Latences mesurées pendant que d'autres runs occupaient la
machine : à comparer entre elles avec prudence (voir la re-mesure au repos plus bas).

*A. Spider dev complet (1 034)*

| Run | Moteur | EX officielle | EM | `answered` : part / précision | Latence p50 / p95 |
|---|---|---|---|---|---|
| `v1-dev-heuristic-oracle` | heuristic | 22,9 % | 12,4 % | 21,3 % / 56,8 % | 37 ms / — |
| `v1-dev-hybrid` | règles 1.0 + embeddings 0.5 | 21,6 % | 11,5 % | 18,9 % / 57,4 % | 62 ms / 133 ms |
| `v1-dev-energy` | énergie (style JEPA) | 18,6 % | 5,5 % | 11,9 % / 39,8 % | 79 ms / 493 ms |
| `v1-dev-beam4` | beam 4, scores heuristiques | 18,0 % | 9,0 % | 18,5 % / 50,8 % | 22 ms / 50 ms |
| `v1-dev-embedding` | embeddings seuls | 0,3 % | 0,2 % | 3,1 % / 0 % | 24 ms / 53 ms |
| `v1-dev-llmsql-coder1.5b` | `llm_sql`, qwen2.5-coder-1.5B, SQL libre | **60,3 %** | 38,0 % | 100 % / 60,3 % | 5,5 s / 7,4 s |
| `v1-dev-llmsqlc-coder1.5b` | `llm_sql_constrained`, même modèle, GBNF du schéma | 57,9 % | 33,0 % | 100 % / 57,9 % | 2,5 s / 14,1 s |

*B. Sous-échantillon déterministe 1/5 (207) ou 1/10 (104) : taille du modèle, avec et sans graphe*

| Run | Moteur | Modèle | EX officielle | Latence p50 |
|---|---|---|---|---|
| `v1-s5-llmsql-lfm2-350m` | SQL libre | LFM2-350M | 9,2 % | 1,1 s |
| `v1-s5-llmsql-qwen2_5-0_5b` | SQL libre | qwen2.5-0.5B | 33,3 % | 1,0 s |
| `v1-s5-llmsql-lfm2-1_2b` | SQL libre | LFM2-1.2B | 17,4 % | 2,5 s |
| `v1-s5-llm-qwen2_5-0_5b` | une décision LLM par transition | qwen2.5-0.5B | 9,2 % | 10,7 s |
| `v1-s10-llm-coder1.5b` | une décision LLM par transition | qwen2.5-coder-1.5B | 10,6 % | 13,2 s |
| `v1-s5-llm-lfm2_350m` | une décision LLM par transition | LFM2-350M | **run échoué** (207 erreurs) | — |

**Lecture.**
- La baseline SQL directe avec un petit modèle « coder » fait 2,6 fois mieux que le système symbolique, mais 150
  fois plus lentement et sans aucune abstention (40 % de ses réponses sont fausses). Même sur le sous-ensemble
  exprimable par la grammaire, elle fait 70,4 % contre 41,6 % : l'écart ne vient pas seulement de la couverture.
  Elle reste **suspecte de contamination** (Spider est très probablement dans les données de qwen2.5-coder) ; les
  modèles généralistes de même taille ou plus petits font 9 à 33 %.
- Le décodage contraint par le schéma ne gagne rien ici (57,9 % contre 60,3 %). Les deux latences ne sont **pas comparables** : à
  sortie de même longueur (~250 jetons lus et écrits par question, dont ~220 d'invite), l'écart 5,5 s / 2,5 s vient
  de la charge machine (`llm_sql` a tourné en même temps que les runs H1 / H2 et l'oracle d'entraînement), pas du
  décodage contraint.
- **Résultat négatif** : un LLM généraliste qui choisit les transitions du graphe (9 à 11 %) fait à peine mieux que
  le tirage au hasard (8,9 %), et 2,5 fois moins bien que les règles, pour 10 à 13 s par question.
- **Résultat négatif** : les embeddings seuls choisissent presque toujours `SELECT *` (la transition dont la
  description est la plus générique) ; en complément des règles, ils retirent 1,3 point.
- Le beam search sur les scores heuristiques est moins bon que le glouton avec retour arrière (18,0 % contre
  22,9 %) : la vraisemblance des règles n'est pas un bon critère de classement entre dérivations complètes.
- *Run échoué* : `v1-s5-llm-lfm2_350m` a échoué sur les 207 exemples (`llama_decode returned -1`). LFM2 a des couches
  récurrentes, dont llama.cpp ne sait pas tronquer l'état à un préfixe, alors que le moteur réutilise le cache KV
  sur le plus long préfixe commun. Corrigé (`LLMScorer._eval` : cache vidé et réutilisation désactivée pour ces
  modèles) ; relancé sous `v1b-s5-llm-lfm2_350m`, puis **interrompu** volontairement (contrôle peu utile, ~34 s par question, CPU nécessaire ailleurs) : ce run est incomplet et ne doit pas être utilisé.

## H1 — ORDER BY / LIMIT

*Hypothèse* : 16 % de Spider dev ne demande, en plus du tier `current`, qu'un tri et/ou une limite (superlatifs
« the youngest », ordre explicite « in descending order of », « top 3 »). Les ajouter à la grammaire comme transitions
typées doit augmenter l'EX sans régression sur `current`.

*Modifications* : `OrderingExtractor` (NLP, en/fr), fournisseurs `input.*orderings`, `input.order_limits`,
`input.sort_columns`, règles `Sorted` / `SortedL` / `Shown` dans `relational_input.bnf`, garde-fou « colonne de tri
devinée » dans `semantic_gaps`.

*Mise au point* : une seule base (concert_singer, 45 questions) : EX inchangé (11/45). Les échecs restants y
demandent 3+ colonnes, un tri sur un agrégat, des comparateurs d'années ou des sous-requêtes.

*Mesure complète* : run `h1-dev-heuristic-sortlimit` (avec trajectoires de référence), comparé à
`v1-dev-heuristic-oracle` (même protocole, grammaire d'origine).

| Mesure | v1 | H1 |
|---|---|---|
| EX officielle | 22,9 % | **26,7 %** |
| EM officielle | 12,4 % | 14,1 % |
| EX easy / medium / hard / extra | 46,4 / 21,5 / 6,9 / 8,4 % | 52,4 / 23,5 / 13,8 / 10,2 % |
| Atteignabilité (dénotation gold dans le graphe) | 31,1 % | **37,6 %** |
| EX quand atteignable | 66,8 % | 65,3 % |
| Transition accuracy | 93,1 % | 93,1 % |
| `answered` : nombre / précision | 220 / 56,8 % | 258 / 58,9 % |

43 exemples gagnés, 4 perdus (les deux « most frequent … airport », justes avant par coïncidence, traités par H3).
Le run a démarré avant que les tiers supportés soient déduits de la grammaire : catégories recalculées avec
`--resummarize --supported current --supported sort_limit`.

## Point 3 — tête de décision entraînée sur Spider train (2026-12-03)

*Entraînement* (`reader_train --reader liquid --spider 3000`) : encodeur LFM2.5-Encoder-230M gelé, tête de choix
(152 k paramètres). Étiquettes obtenues par exécution (trajectoire de référence) sur 3 000 questions de Spider train
tirées de 140 bases **disjointes des 20 bases de dev** : 1 246 questions étiquetées (26 497 décisions), 1 457 non
atteignables, 297 hors budget (1 h 50 d'oracle). Séparation par base : exactitude de choix 96,1 % sur les bases de
validation, **86,4 %** sur les bases de calibration (temperature 4,0 ; ensemble conforme : couverture 99 %, taille
moyenne 2,1, singleton 25 %).

*Mesure* (Spider dev complet, même grammaire que `h23b`) :

| Run | Moteur | EX officielle | EM | `answered` : nombre / précision | Latence p50 / p95 |
|---|---|---|---|---|---|
| `h23b-dev-heuristic` | règles seules | **29,3 %** | **16,3 %** | 255 / 63,1 % | 71 ms / 154 ms |
| `p3-dev-reader-liquid-spider` | tête seule | 28,5 % | 7,8 % | 3 / 100 % | 334 ms / 782 ms |
| `p3-dev-rules-reader-liquid-spider-v2` | règles × tête (poids 1 / 1) | 28,9 % | 7,4 % | 158 / 58,2 % | 417 ms / 1 143 ms |

Latences mesurées pendant que la campagne v1 occupait la machine (charge ~15 sur 12 cœurs) : valeurs absolues
surestimées, mais le rapport est net : la phase de décision passe de 35 ms (p50) à 303 ms avec la tête, car
l'encodeur relit question + état à chaque décision (14 décisions médianes par question).

**Lecture.**
- **Résultat négatif** : la tête apprise sur 140 bases ne fait pas mieux que les règles sur des bases inconnues
  (28,5 % contre 29,3 %), et leur combinaison non plus (28,9 %). Avec les poids 1 / 1, la combinaison n'a pas été
  ajustée ; un réglage des poids devra se faire sur les bases de calibration de train, pas sur dev.
- Les deux moteurs sont **complémentaires** : la tête gagne 44 questions et en perd 52 par rapport aux règles ;
  l'un ou l'autre a raison sur 347 questions (33,6 %). La combinaison par produit ne récupère pas cette
  complémentarité (27 gagnées, 31 perdues).
- L'EM baisse de moitié à EX presque égal : la tête choisit des formes équivalentes par dénotation
  (`COUNT(colonne)` au lieu de `COUNT(*)`), parce que l'oracle par exécution accepte la première dérivation
  équivalente, pas la forme canonique. C'est une conséquence directe des étiquettes par exécution.
- Erreurs typiques de la tête : colonne projetée et colonne filtrée inversées (« the air date of TV series with
  Episode X » → `SELECT Episode … WHERE Air_Date = X`), projection de la colonne de tri au lieu de l'entité. La
  plupart de ces erreurs touchent la liaison colonne/rôle, que les règles lisent dans la syntaxe.
- Abstention : la tête seule ne se déclare sûre que pour 3 questions (ensemble conforme rarement singleton) :
  elle est honnête mais inutilisable comme garde-fou en l'état.
- Plafond inchangé : sans gain d'atteignabilité, tout modèle de décision reste borné par le graphe (37,6 % avec H1,
  à mesurer pour H2+H3).

*Incident corrigé* : un premier run `p3-dev-rules-reader-liquid-spider` était identique à la tête seule car la valeur
par défaut `rules_weight` du moteur était filtrée par `engine_options` ; corrigé et couvert par
`test_engine_defaults_reach_the_decision_model`. Ce run est conservé mais ne doit pas être utilisé.

*Re-mesure de latence machine au repos* (sous-échantillon 1/5, 207 questions, `rest-s5-*`) : règles p50 39 ms,
p95 95 ms, p99 230 ms ; tête seule p50 272 ms, p95 643 ms, p99 842 ms. La tête ne tient pas la cible de 200 ms
dans sa forme actuelle (encodeur rappelé à chaque décision).

## H4 — liaison des valeurs par le contenu de la base — `h4-dev-heuristic` (2026-12-03)

*Diagnostic* (`rest-dev-heuristic`, sous-ensemble exprimable `current`, 262 échecs) : erreurs `select` 141,
`tables` 73, `where_columns` 32. Une part importante vient de la liaison valeur → colonne : « Kabul » non reconnu
(seules 200 valeurs par colonne étaient lues ; world_1 a 4 079 villes), « are » lu comme le code pays `ARE`, codes
courts (« CV », « PP ») ignorés, `concert_ID = 2014` ou `Teacher_ID = 32` choisis faute de vérifier que le nombre
est plausible, années stockées en texte inaccessibles aux nombres.

*Modifications* (aucune connaissance du domaine, seulement le contenu de la base) :
- index de toutes les valeurs textuelles distinctes (jusqu'à 5 000 par colonne) ; un mot de 3 lettres ou moins,
  ou un mot vide, ne vaut valeur qu'à casse égale (« USA », « CV » oui ; « are » non) ;
- profil des colonnes (`app/db/profiles.py`) : plage min / max des colonnes numériques et des colonnes texte qui ne
  contiennent que des nombres ; une valeur hors de la plage élargie de son étendue est incompatible (contrainte
  dure) ; une valeur dans la plage réelle est favorisée ; une colonne texte numérique se compare à un nombre ;
- le lieur (index des valeurs, vocabulaire de correction) est construit une fois par base, plus à chaque question.

*Mise au point* sur 5 bases (world_1, cre_Doc_Template_Mgt, tvshow, concert_singer, course_teach) : 86 → 104 / 341,
aucune perte. Puis mesure complète.

| Run | EX officielle | EM | `answered` : nombre / précision | Latence p50 / p95 / p99 |
|---|---|---|---|---|
| `rest-dev-heuristic` (H1 + H2 + H3) | 29,3 % | 16,3 % | 255 / 63,1 % | 38 / 80 / 176 ms |
| `h4-dev-heuristic` | **31,5 %** | 17,9 % | 268 / **65,7 %** | 36 / 80 / 219 ms |

25 gagnés, 2 perdus (justes avant par coïncidence : un `COUNT` sans `GROUP BY`, une jointure sans `HAVING`). Hors
des 5 bases de mise au point, le gain est de 7 exemples : l'effet est concentré sur les bases riches en valeurs
textuelles. Latence mesurée pendant qu'une mesure d'oracle tournait.

## H5 — colonnes affichées et « pour chaque X » — `h5-dev-heuristic` (2026-12-03)

*Diagnostic* (`h4-dev-heuristic`, tiers exprimables) : 184 erreurs `select`, dont 69 `SELECT *` (la colonne
demandée est reconnue mais pas comptée comme affichée) et 69 avec une colonne de moins que le gold (souvent un
regroupement manqué : « for each singer name, what is the total sales »).

*Modifications* (`heuristic.py`) :
- une colonne est « affichée » si elle est nommée avant la première table ; **sans table nommée**, le repère devient
  la première valeur (« What is the template type code for template type description "Book" ») ;
- un attribut collé à une valeur (« abbreviation 'UAL' », « series named "Sky Radio" ») est une condition, pas une
  colonne affichée ;
- un attribut ou une table nommés juste après « for each / each / every / per / for different » rendent le
  regroupement très probable et l'agrégat global improbable ; cet attribut est favorisé comme clé.

Mise au point sur 8 bases, puis mesure complète : **33,0 %** (+15, aucune perte), `answered` 284 / 66,9 %,
latence p50 37 ms.

## H6 — formes courtes des noms de colonnes — `h6-dev-heuristic` (2026-12-03)

*Diagnostic* : 57 `SELECT *` restants ; la colonne n'est pas reconnue sous la forme employée par la question
(« description » pour `section_description`, « emails » pour `email_address`, « pixel aspect ratio » pour
`Pixel_aspect_ratio_PAR`, « names of cartoons » quand la table n'a pas de colonne de nom).

*Modification* : à l'import SQLite (`short_aliases`), alias générés depuis le seul nom de colonne : préfixe qui
répète le nom de la table retiré, sigle final formé des initiales retiré, suffixe générique (« address ») retiré ;
pour une table sans colonne « name », alias « name » sur la première colonne texte non clé.

Mise au point sur 4 bases, puis mesure complète : **34,4 %** (19 gagnés, 4 perdus), EM 19,8 %, `answered`
306 / 67,0 %, latence p50 35 ms, p95 82 ms. Pertes : formes courtes ambiguës (« descriptions » lu comme
`Document_Description` au lieu de `Template_Type_Description` dans une coordination elliptique ; « type of pets »).

### Bilan de la journée (même protocole, Spider dev complet, heuristique seule)

| Étape | EX officielle | `answered` : nombre / précision | Latence p50 |
|---|---|---|---|
| Grammaire d'origine | 22,9 % | 220 / 56,8 % | 37 ms |
| + H1 tri / limite | 26,7 % | 258 / 58,9 % | — |
| + H2 / H3 colonnes multiples, classement de groupes | 29,3 % | 255 / 63,1 % | 38 ms |
| + H4 valeurs liées par le contenu de la base | 31,5 % | 268 / 65,7 % | 36 ms |
| + H5 colonnes affichées, « pour chaque » | 33,0 % | 284 / 66,9 % | 37 ms |
| + H6 formes courtes des colonnes | **34,4 %** | 306 / 67,0 % | 35 ms |

Toutes les modifications sont générales (aucun mot propre à une base) ; chacune a été mise au point sur quelques
bases de dev puis mesurée sur les 20. Le risque de sur-ajustement à Spider dev est réel à force d'itérations : la
vérification finale se fera sur le split test et sur Spider-CG / Dr.Spider.

## Plafond du graphe après H1–H3 — `h23-dev-heuristic-oracle`

Même protocole que `v1-dev-heuristic-oracle`, code de `h23b` (avant H4) : dénotation gold atteignable pour
**39,3 %** des exemples (406 ; 543 non atteignables, 85 hors budget), contre 31,1 % avec la grammaire d'origine.
EX de l'heuristique quand c'est atteignable : 69,7 % ; transition accuracy 93,6 %. Un modèle de décision parfait
resterait sous 40 % avec cette grammaire : l'expressivité (sous-requêtes, HAVING, opérations ensemblistes) reste le
premier plafond.
