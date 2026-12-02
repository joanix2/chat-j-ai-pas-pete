"""Contraintes contextuelles sur les candidats (`@source.nom(...) as v where differs(x)`).

Une contrainte retourne `None` si le candidat est autorisé, sinon le motif de l'interdiction.
"""
from __future__ import annotations

from typing import Any, Callable, Sequence

from .providers.base import Candidate

Constraint = Callable[[Candidate, Sequence[Any]], str | None]


def _same(a: Any, b: Any) -> bool:
    ida = a.id if isinstance(a, Candidate) else a
    idb = b.id if isinstance(b, Candidate) else b
    return ida == idb


def differs(candidate: Candidate, args: Sequence[Any]) -> str | None:
    """Le candidat doit différer de toutes les valeurs déjà liées."""
    for other in args:
        if _same(candidate, other):
            return f"« {candidate.name} » est déjà utilisé (différent de {getattr(other, 'name', other)} requis)"
    return None


def same_type(candidate: Candidate, args: Sequence[Any]) -> str | None:
    """Le candidat doit avoir le même type de données que les valeurs liées."""
    for other in args:
        t = other.type if isinstance(other, Candidate) else other
        if candidate.type != t:
            return f"type {candidate.type} incompatible avec {t}"
    return None


CONSTRAINTS: dict[str, Constraint] = {"differs": differs, "same_type": same_type}
