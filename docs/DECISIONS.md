# Décisions d'architecture (benchmark Text-to-SQL)

**Cible produit (2026-12-02)** : moins de 200 ms par question sur CPU, avec au moins 95 % de réponses justes.
Conséquences pour toutes les décisions ci-dessous :
- la latence p95 est rapportée à côté de l'exactitude pour chaque moteur ;
- un appel LLM par transition (20 à 30 s mesurés) est exclu en production ;
- le neuronal ne doit servir qu'aux décisions réellement ambiguës, ou être un petit encodeur.

Sur Spider ouvert, 95 % d'EX n'est pas réaliste : les meilleurs systèmes publiés, avec de grands LLM, sont autour de
85 à 91 %, et le gold contient lui-même des erreurs. La cible se mesure donc comme **précision des réponses
présentées comme fiables** (`answered_correct`), avec la couverture rapportée à part : refuser plutôt que se
tromper.

Chaque décision indique son motif et ce qui la remettrait en cause.

1. **Réutiliser le pipeline existant plutôt qu'un nouveau moteur.** Les quatre onglets partagent déjà
   `QuestionPipeline` (NLP → grammaire → dérivation → plan relationnel → SQLGlot → SQLite). Les moteurs de décision
   ne remplacent que le choix des transitions. *Remise en cause* : un moteur qui aurait besoin d'un autre langage
   cible.

2. **Interface de décision au niveau transition** (`TransitionScorer.score(state, question, context, actions)`),
   enveloppée dans le `DecisionModel` existant. Tous les moteurs bénéficient du masquage, du retour arrière, de la
   validation et de la compilation communs : la comparaison isole la qualité des décisions.

3. **Évaluateur officiel importé tel quel** (`test-suite-sql-eval`), appelé en processus pour le score par exemple et
   en sous-processus (`evaluation.py --etype all`) pour le rapport. Le seul prétraitement est le retrait des alias de
   projection (sans effet sur le résultat, refusés par `process_sql`). Les deux chemins sont vérifiés concordants
   (`tests/test_benchmark_platform.py`).

4. **Couverture DSL statique** (sqlglot sur le SQL gold) plutôt que par tentative : elle ne dépend pas d'un moteur
   et sert de dénominateur stable. Les tiers supportés sont déduits de la grammaire (`runner.supported_tiers`) et
   enregistrés dans chaque run, pour que la taxonomie suive l'évolution de la grammaire.

5. **Trajectoire de référence par exécution**, non par traduction SQL → DSL. Une traduction inverse imposerait une
   forme canonique unique ; la recherche par dénotation accepte n'importe quelle dérivation équivalente et mesure
   aussi l'atteignabilité (plafond du graphe). Coût : environ 0,3 s par exemple, budget borné (`--oracle-budget`).

6. **LLM via llama.cpp, GGUF Q4_K_M, CPU.** La machine a 4 Go de VRAM et un torch CPU ; llama.cpp donne l'accès
   direct aux logits (masquage exact sur les options) et aux grammaires GBNF (baseline contrainte). Les options sont
   présentées sous forme de lettres décrites en langue naturelle ; le biais de position est compensé par la moyenne
   de deux ordres (direct et inversé), et le cache KV est réutilisé sur le plus long préfixe commun.

7. **Baselines avec le même modèle et la même invite schéma** : `llm_sql` (libre) et `llm_sql_constrained` (GBNF
   limitant les identifiants au schéma). Elles passent par le même runner et le même évaluateur.

8. **Instantanés de code pour les campagnes**, avec empreinte `tree_hash` : le développement continue pendant les
   mesures longues sans les contaminer.

9. **H1 (ORDER BY / LIMIT) dans la grammaire, pas dans le moteur.** Le tri est une transition typée
   (`Sorted` / `SortedL`), alimentée par un extracteur d'ordre (superlatifs, ordre explicite, « top N »). Un
   superlatif est lu comme sélection de ligne quand il suit « with / has / of / the… », sauf dans une question de
   valeur (« what is the maximum … ») où la lecture agrégat reste préférée.

10. **Le neuronal est un modèle de décision, pas un LLM génératif (2026-12-03).** Pas de décodeur : un encodeur
    gelé (LFM2.5-Encoder-230M ou CamemBERT-base) lit la question, l'état et les options autorisées ; une petite tête
    de choix les classe. Le graphe garantit la validité, la tête ne fait que trancher. Moteurs `reader_liquid` et
    `reader_camembert`. Les moteurs à LLM génératif (`llm`, `llm_beam`, `llm_sql*`) restent comme **contrôles et
    baselines** de comparaison (« 7B sans moteur symbolique »), pas comme cible produit.

11. **Réseau liquide conditionné par le schéma (2026-12-03).** Le lecteur gelé lisait la question sans le schéma
    (tête à 28,5 %, ~270 ms). Nouveau modèle `liquidnet` : un **méta-réseau** lit le diagramme UML une fois par base
    (encodeur de graphe sur tables, colonnes, types, clés, associations, profil du contenu ; lecture des nœuds par
    mots statiques ou par l'encodeur gelé LFM2.5, quelques secondes au plus) et règle la dynamique d'une **cellule
    CfC** (modulation FiLM de l'entrée et des constantes de temps). Seule la question entre dans la cellule, sous forme
    de mots statiques et de liens symboliques déjà calculés ; les options sont les nœuds du schéma ou les productions
    de la grammaire. La latence par question ne dépend que de la petite cellule. *Remise en cause* : si l'ablation
    sans conditionnement par le schéma fait aussi bien, le gain ne vient pas de l'UML.
