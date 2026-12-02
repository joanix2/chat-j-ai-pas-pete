"""Modèle de données d'une grammaire (indépendant de tout moteur, de SQL et de l'UI).

Trois catégories de symboles dans le corps d'une production :
- terminal statique        "SELECT"
- référence à une règle    Attribute(t)          (arguments : variables du contexte)
- symbole dynamique        @schema.attributes(t) as a where differs(t)   (fournisseur de symboles)

Sémantique des variables (voir README, « Grammaires contextuelles ») :
- un paramètre `?x` d'une règle est une *sortie* : la règle doit lier `x` (via `as x` ou en le
  transmettant à une sous-règle) et la variable de l'appelant est alors liée à cette valeur ;
- un paramètre `x` est une *entrée* : la valeur de l'argument est copiée à l'entrée de la règle ;
- l'ordre de décision des éléments d'une production est l'ordre topologique « producteur avant
  consommateur » (stable), indépendant de l'ordre de sérialisation (gauche -> droite).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterator

EPSILON = "ε"


@dataclass(frozen=True, slots=True)
class Arg:
    """Argument d'une référence : variable (`t`, `a.type`, `type(a)`) ou littéral."""

    kind: str  # "var" | "lit"
    value: Any
    attr: str | None = None

    def __str__(self) -> str:
        if self.kind == "lit":
            return json.dumps(self.value, ensure_ascii=False)
        return f"{self.value}.{self.attr}" if self.attr else str(self.value)


@dataclass(frozen=True, slots=True)
class Where:
    """Contrainte contextuelle sur les candidats d'un symbole dynamique : `where differs(t1)`."""

    name: str
    args: tuple[Arg, ...] = ()

    def __str__(self) -> str:
        return f"where {self.name}({', '.join(map(str, self.args))})"


@dataclass(frozen=True, slots=True)
class Param:
    name: str
    out: bool = False

    def __str__(self) -> str:
        return ("?" if self.out else "") + self.name


@dataclass(frozen=True, slots=True)
class Symbol:
    value: str  # texte du terminal, nom de la règle ou chemin du fournisseur (`schema.tables`)
    terminal: bool
    args: tuple[Arg, ...] = ()
    provider: bool = False
    bind: str | None = None  # `as v` (symboles dynamiques)
    where: tuple[Where, ...] = ()

    @property
    def is_rule(self) -> bool:
        return not self.terminal and not self.provider

    @property
    def leaf(self) -> bool:
        """Terminal ou symbole dynamique : feuille de l'arbre de dérivation."""
        return self.terminal or self.provider

    @property
    def kind(self) -> str:
        return "terminal" if self.terminal else "dynamic" if self.provider else "rule"

    def __str__(self) -> str:
        if self.terminal:
            return json.dumps(self.value, ensure_ascii=False)
        text = ("@" if self.provider else "") + self.value
        if self.args:
            text += f"({', '.join(map(str, self.args))})"
        if self.bind:
            text += f" as {self.bind}"
        for w in self.where:
            text += f" {w}"
        return text


@dataclass(frozen=True, slots=True)
class Production:
    """Une alternative `rule ::= s1 s2 ...`. Un corps vide est une production vide (ε)."""

    rule: str
    index: int
    symbols: tuple[Symbol, ...]
    label: str | None = None  # nom de nœud AST (`-> Label`)
    line: int | None = None
    weight: float | None = None  # pondération par défaut (`[3]`)

    @property
    def id(self) -> str:
        return f"{self.rule}#{self.index}"

    @property
    def text(self) -> str:
        return " ".join(str(s) for s in self.symbols) or EPSILON


@dataclass(frozen=True, slots=True)
class Diagnostic:
    severity: str  # "error" | "warning" | "info"
    code: str
    message: str
    line: int | None = None
    column: int | None = None
    rule: str | None = None


class GrammarError(ValueError):
    """Grammaire inutilisable (erreurs de compilation)."""

    def __init__(self, diagnostics: list[Diagnostic]):
        self.diagnostics = diagnostics
        messages = "; ".join(d.message for d in diagnostics if d.severity == "error")
        super().__init__(messages or "grammaire invalide")


@dataclass
class Grammar:
    rules: dict[str, list[Production]] = field(default_factory=dict)
    rule_lines: dict[str, int] = field(default_factory=dict)
    params: dict[str, tuple[Param, ...]] = field(default_factory=dict)
    start: str | None = None  # directive @start
    collapse: set[str] = field(default_factory=set)  # directive @collapse
    drop: set[str] = field(default_factory=set)  # directive @drop (terminaux)

    def production(self, production_id: str) -> Production:
        rule, _, index = production_id.rpartition("#")
        try:
            return self.rules[rule][int(index)]
        except (KeyError, ValueError, IndexError):
            raise KeyError(f"production inconnue : {production_id}") from None

    def productions(self) -> Iterator[Production]:
        for prods in self.rules.values():
            yield from prods

    def rule_params(self, rule: str) -> tuple[Param, ...]:
        return self.params.get(rule, ())

    @property
    def has_ast_rules(self) -> bool:
        return bool(self.collapse or self.drop or any(p.label for p in self.productions()))

    @property
    def is_contextual(self) -> bool:
        return any(s.provider or s.args for p in self.productions() for s in p.symbols)
