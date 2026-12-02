from pathlib import Path

import pytest

from app.core.compiler import compile_grammar

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"

SQL_SPEC = '''
Query ::= "SELECT" Attribute "FROM" Table Condition
Table ::= "Customers" | "Orders"
Attribute ::= "id" | "name" | "amount"
Condition ::= "WHERE" Predicate | ""
Predicate ::= Attribute Comparator Value
Comparator ::= "=" | ">" | "<" | "LIKE"
Value ::= "100" | "'Paris'"
'''

# Récursion non linéaire : n'importe quelle limite de profondeur/nœuds doit être respectée.
RECURSIVE = '''
E ::= E "+" E | "(" E ")" | "n"
'''


def compile_text(text: str, start: str | None = None):
    return compile_grammar(text, start)


@pytest.fixture
def sql():
    return compile_grammar(SQL_SPEC)


@pytest.fixture
def recursive():
    return compile_grammar(RECURSIVE)


@pytest.fixture(params=["sql", "arithmetic", "logic"])
def example(request):
    return compile_grammar((EXAMPLES / f"{request.param}.bnf").read_text(encoding="utf-8"))


@pytest.fixture(autouse=True, scope="session")
def _isolated_workspace(tmp_path_factory):
    """Les tests n'écrivent jamais dans `data/` : espace de travail temporaire (schéma ecommerce, base Faker)."""
    from app.services import Workspace, set_workspace

    set_workspace(Workspace(tmp_path_factory.mktemp("data")))
    yield
    set_workspace(None)
