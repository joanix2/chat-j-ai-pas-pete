# Grammar Playground

Éditeur de grammaires BNF, visualisation du réseau de transitions, génération procédurale d'arbres de dérivation / AST et export de datasets (JSON / JSONL).

Le moteur de transitions est **symbolique et générique** : il ne contient aucune logique propre à SQL. Les décisions (quelle production appliquer) sont déléguées à un modèle de décision interchangeable (aléatoire, pondéré, et à terme neuronal).

## Installation et lancement

Python 3.12 ou plus.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Interface : <http://127.0.0.1:8000> · documentation OpenAPI : <http://127.0.0.1:8000/docs>

Tests : `python -m pytest -q`

Aucune dépendance front (pas de Node) : HTML/CSS, JavaScript natif (modules ES) et D3.js v7 embarqué dans `app/static/js/vendor/`.

## Syntaxe des grammaires

```bnf
# commentaire
@start Query                         # symbole initial (défaut : première règle)
@drop "SELECT" "FROM"                # terminaux absents de l'AST
@collapse Condition                  # non-terminaux remplacés par leurs enfants dans l'AST

Query ::= "SELECT" Attribute "FROM" Table Condition -> Select
Table ::= "Customers" | "Orders"
Condition ::= "WHERE" Predicate | ""   # "" ou ε : production vide
```

- Non-terminal : identifiant (`Query`), terminal : chaîne entre guillemets (`"FROM"`), alternatives séparées par `|`.
- `-> Label` (en fin d'alternative) nomme le nœud AST produit par cette alternative. Sans étiquette, le nœud AST porte le nom de la règle.
- Les règles commençant par `@` sont des directives. Les productions sont identifiées par `Règle#i` (`i` = index de l'alternative, à partir de 0) ; c'est la clé des pondérations.
- Un AST n'est produit que si la grammaire contient au moins une étiquette, un `@drop` ou un `@collapse`.
- Un commentaire `# weights: {...}` en tête d'un fichier de `examples/` fournit les pondérations par défaut de l'exemple.

Validation : erreurs de syntaxe (avec ligne/colonne), règles non définies ou dupliquées, règles non productives (aucune dérivation finie), règles inaccessibles, symbole initial sans dérivation finie, récursions.

## Sémantique des limites

- La racine a la profondeur 0. `max_depth` borne la profondeur de tout nœud de l'arbre ; `max_nodes` borne le nombre total de nœuds.
- Le moteur **masque exactement** les actions : une production n'est proposée que si, après son application, tous les symboles encore en attente peuvent être terminés dans les limites restantes (profondeur minimale et nombre de nœuds minimal calculés par point fixe). Une génération ne peut donc ni échouer en cours de route ni dépasser les limites.
- Si les limites sont trop strictes pour la grammaire, l'API renvoie une erreur 422 explicite (profondeur minimale requise indiquée).
- Graine : l'arbre `i` d'un lot utilise la graine `seed + i` ; une même graine reproduit exactement les mêmes arbres.

## Architecture

```
app/
  core/
    grammar.py      modèle de grammaire (Symbol, Production, Grammar)
    parser.py       tokenizer + parseur BNF avec récupération d'erreurs
    validation.py   analyses (productivité, accessibilité, profondeur / nœuds minimaux)
    compiler.py     grammaire compilée, résumé des règles, graphe de transitions
    nodes.py        nœuds d'arbre immuables, rendu de l'expression, AST
    transition.py   moteur générique : State, Action, TransitionEngine
    decision.py     DecisionModel (abstrait), Random, Weighted
    generator.py    boucle de génération, trajectoire, rejeu
  schemas/          modèles Pydantic des requêtes et réponses
  api/              routeurs FastAPI (grammar, transition, generation)
  templates/        index.html (Jinja2)
  static/           CSS, JS (app, api, grammar_graph, ast_tree) et D3
examples/           sql.bnf, arithmetic.bnf, logic.bnf
tests/              pytest
```

Le moteur est **sans état** : un état se reconstruit en rejouant une trajectoire (liste d'identifiants de production). L'API de transition est donc idempotente et le dataset exporté permet de rejouer chaque dérivation (`generator.replay`).

### Brancher un modèle neuronal

```python
from app.core.decision import DecisionModel

class NeuralDecisionModel(DecisionModel):
    def select(self, state, available_actions):
        # state.tree(), state.expression(partial=True), state.pending_symbols(),
        # state.focus (nœud à développer), state.trajectory : contexte pour l'encodeur
        scores = self.model(encode(state), [a.production_id for a in available_actions])
        return available_actions[int(scores.argmax())]
```

Les actions reçues sont déjà masquées par le moteur : le modèle ne peut pas produire d'action invalide. Passer la fabrique du modèle à `generator.generate(grammar, config, model_factory=...)`.

Autres points d'extension : masques dynamiques ou contraintes typées dans `TransitionEngine.available_actions`, nouveaux formats d'AST dans `nodes.normalize_ast`.

## API REST

| Méthode | Route | Rôle |
| --- | --- | --- |
| POST | `/api/grammar/validate` | diagnostics seuls |
| POST | `/api/grammar/compile` | diagnostics + résumé des règles (productions, profondeur / nœuds minimaux) |
| POST | `/api/grammar/graph` | graphe de transitions (nœuds NT / productions / terminaux, arêtes) |
| POST | `/api/transition/init` | état initial + actions disponibles |
| POST | `/api/transition/actions` | état et actions après une trajectoire donnée |
| POST | `/api/transition/step` | applique une action à une trajectoire |
| POST | `/api/generate` | génère `count` arbres (dérivation, AST, trajectoire) |
| POST | `/api/export` | dataset en `json` ou `jsonl` (téléchargement) |
| GET | `/api/examples` | grammaires d'exemple |

Corps commun : `{"grammar": "...", "start": null}`. Génération : `count`, `seed`, `max_depth` (12), `max_nodes` (200), `weights` (`{"Table#0": 3}`). Transition : `trajectory` (identifiants de production appliqués dans l'ordre) et `action`. Une grammaire invalide, des limites irréalisables ou une pondération sur une production inconnue renvoient 422 avec un message et la liste des diagnostics.

## Format du dataset

Un exemple par dérivation :

```json
{
  "grammar_id": "2399119042b9", "grammar": "...", "start": "Query",
  "seed": 42, "index": 0, "max_depth": 12, "max_nodes": 200, "weights": {},
  "expression": "SELECT id FROM Orders",
  "tree": {"id": 0, "type": "nonterminal", "name": "Query", "production": "Query#0", "depth": 0, "created": 0, "expanded": 1, "children": ["..."]},
  "ast": {"id": 0, "type": "Select", "value": null, "production": "Query#0", "children": ["..."]},
  "depth": 2, "node_count": 8,
  "trajectory": [{"step": 1, "node_id": 0, "rule": "Query", "pending": ["Query"], "available": ["..."], "selected": {"production_id": "Query#0", "index": 0, "text": "..."}, "selected_index": 0, "node_depth": 0, "depth": 1, "node_count": 6}]
}
```

`json` : `{"version": 1, "grammar_id", "grammar", "count", "examples": [...]}` ; `jsonl` : un exemple par ligne. L'option « inclure la grammaire » ajoute le texte de la grammaire à chaque exemple.

## Interface

- **Gauche** : éditeur BNF (compilation à la volée, erreurs repérées dans la marge) et paramètres de génération.
- **Centre** : graphe de la grammaire (D3, force). « Dépendances » : réseau statique ; « Actions » : réseau dynamique (nœud en cours, actions disponibles, production choisie, compteurs d'utilisation). La sélection d'un nœud affiche son inspecteur ; les poids se modifient directement dans l'inspecteur d'une production. Accessibles : mise en évidence des nœuds sortants / entrants.
- **Droite** : arbre de dérivation ou AST, navigation entre les arbres générés, mode pas à pas (lecture, curseur) et inspecteur de nœud ; on peut replier un sous-arbre en cliquant sur son cercle.
- **Bas** : expression générée, JSON de l'arbre / de l'AST / de la génération, trajectoire de décisions (cliquer une ligne positionne le pas à cette décision), diagnostics.
- **Dérivation manuelle** : choisir soi-même chaque production parmi les actions valides, avec annulation.
- Séparateurs redimensionnables (mémorisés), thème clair / sombre.
