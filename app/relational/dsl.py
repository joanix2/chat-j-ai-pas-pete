"""Mise en forme canonique du DSL relationnel."""
from __future__ import annotations

from collections.abc import Iterable


def format_dsl(tokens: Iterable[str]) -> str:
    """`SCAN ( T ) , X` devient `SCAN(T), X` : pas d'espace avant `,` `)` `(`, ni après `(`.

    Les jetons sont ceux des feuilles de l'arbre ; les littéraux contenant des espaces restent intacts.
    """
    out = ""
    prev = ""
    for tok in tokens:
        if not out:
            out = tok
        elif tok in (",", ")", "("):
            out += tok
        elif prev == "(":
            out += tok
        else:
            out += " " + tok
        prev = tok
    return out
