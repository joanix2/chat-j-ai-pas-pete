"""Contraintes contextuelles sur les candidats (`@source.nom(...) as v where differs(x)`).

Une contrainte retourne `None` si le candidat est autorisé, sinon le motif de l'interdiction.
"""
from __future__ import annotations

from typing import Any, Callable, Sequence

from ..db.profiles import plausible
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


def at_least(candidate: Candidate, args: Sequence[Any]) -> str | None:
    """La valeur du candidat doit être >= celle des candidats liés (bornes ordonnées, BETWEEN)."""
    for other in args:
        a, b = candidate.metadata.get("value"), getattr(other, "metadata", {}).get("value")
        if a is not None and b is not None and a < b:
            return f"{candidate.name} < {other.name}"
    return None


def _span(c: Any) -> tuple[int, int] | None:
    md = getattr(c, "metadata", None) or {}
    return (md["start"], md["end"]) if "start" in md and "end" in md else None


def after(candidate: Candidate, args: Sequence[Any]) -> str | None:
    """Le fragment du candidat doit se trouver après celui des valeurs liées (ordre dans la question)."""
    cs = _span(candidate)
    for other in args:
        os_ = _span(other)
        if cs and os_ and cs[0] < os_[1]:
            return f"« {candidate.name} » doit suivre « {other.name} » dans la question"
    return None


def before(candidate: Candidate, args: Sequence[Any]) -> str | None:
    """Le fragment du candidat doit précéder celui des valeurs liées."""
    cs = _span(candidate)
    for other in args:
        os_ = _span(other)
        if cs and os_ and cs[1] > os_[0]:
            return f"« {candidate.name} » doit précéder « {other.name} » dans la question"
    return None


def disjoint(candidate: Candidate, args: Sequence[Any]) -> str | None:
    """Le fragment du candidat ne doit pas chevaucher celui des valeurs liées (une occurrence, un seul rôle)."""
    cs = _span(candidate)
    for other in args:
        os_ = _span(other)
        if cs and os_ and cs[0] < os_[1] and os_[0] < cs[1]:
            return f"« {candidate.name} » chevauche « {other.name} »"
    return None


def compatible(candidate: Candidate, args: Sequence[Any]) -> str | None:
    """Une valeur extraite doit être sémantiquement compatible avec l'attribut comparé.

    - une entité reconnue dans un attribut précis (gazetteer) ne peut qu'être comparée à cet attribut ;
    - un montant ne se compare qu'à un attribut monétaire (ou sans sémantique déclarée) ;
    - une quantité physique ne se compare qu'à un attribut de type QUANTITY (ou sans sémantique déclarée) ;
    - une égalité implicite « restreinte » (la question a aussi un comparateur explicite) ne porte que sur une
      valeur textuelle ou booléenne : « clients de Lyon de plus de 30 ans »."""
    md = candidate.metadata
    for other in args:
        om = getattr(other, "metadata", None) or {}
        sem = om.get("semantic_type")
        if md.get("attribute") and om.get("qualified") and md["attribute"] != om["qualified"]:
            return f"« {candidate.name} » est une valeur de {md['attribute']}, pas de {om['qualified']}"
        if om.get("profile") and not plausible(md.get("value"), om["profile"]):
            p = om["profile"]
            return f"{md.get('value')} est hors de la plage de {om.get('qualified')} ({p['min']} à {p['max']})"
        if md.get("input_type") == "MONEY" and sem not in (None, "MONEY"):
            return f"un montant ne se compare pas à un attribut {sem}"
        if md.get("input_type") == "QUANTITY" and sem not in (None, "QUANTITY"):
            return f"une quantité ne se compare pas à un attribut {sem}"
        if om.get("implicit") and not md.get("implicit_boolean") and bool(om.get("negation")) != bool(md.get("negated")):
            # (un booléen nié est déjà la valeur « faux » : il se compare par égalité)
            return ("une valeur niée (« pas à Paris ») appelle une différence, une valeur affirmée une égalité")
        if om.get("implicit") and om.get("restricted") and not (md.get("input_type") in ("ENTITY", "TEXT")
                                                                 or md.get("implicit_boolean")):
            return ("égalité implicite réservée aux valeurs textuelles : la question contient un comparateur "
                    "explicite pour les nombres et les dates")
    return None


def aggregable(candidate: Candidate, args: Sequence[Any]) -> str | None:
    """Le type de la colonne doit convenir à la fonction d'agrégation liée (ex. AVG sur un numérique)."""
    from .providers.relational import AGGREGATES

    for fn in args:
        allowed = AGGREGATES.get(fn.name)
        if allowed is not None and candidate.type not in allowed:
            return f"{fn.name} inapplicable au type {candidate.type}"
    return None


def unused(candidate: Candidate, args: Sequence[Any], used: frozenset[str] | set[str] = frozenset()) -> str | None:
    """Une occurrence extraite de la question ne sert qu'une fois dans la dérivation (contrainte à état :
    `used` = identifiants des candidats déjà présents dans l'arbre)."""
    group = candidate.metadata.get("group")
    if candidate.id in used or (group and f"group:{group}" in used):
        return f"« {candidate.name} » est déjà utilisé dans la dérivation"
    return None


STATEFUL = frozenset({"unused"})  # contraintes qui reçoivent aussi l'ensemble des candidats déjà utilisés

CONSTRAINTS: dict[str, Constraint] = {"differs": differs, "same_type": same_type, "at_least": at_least,
                                      "unused": unused, "aggregable": aggregable,
                                      "after": after, "before": before, "disjoint": disjoint,
                                      "compatible": compatible}
