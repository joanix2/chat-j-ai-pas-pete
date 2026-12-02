"""Interface commune des compilateurs cibles (SQL, et à terme d'autres langages)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from ..schema.model import Schema


class CompileError(ValueError):
    """AST ou plan non compilable vers la cible."""


@dataclass
class CompiledQuery:
    target: str  # "sql"
    text: str  # texte paramétré (`:p1`)
    params: dict[str, Any]
    inlined: str  # même requête avec littéraux, pour affichage uniquement
    columns: list[dict[str, Any]] = field(default_factory=list)  # schéma de sortie

    def to_dict(self) -> dict[str, Any]:
        return {"target": self.target, "text": self.text, "params": self.params, "inlined": self.inlined,
                "columns": self.columns}


@runtime_checkable
class Compiler(Protocol):
    name: str
    target: str

    def compile(self, ast: dict[str, Any], schema: Schema | None = None) -> CompiledQuery:
        """Compile un AST normalisé en requête cible ; lève `CompileError` ou `AstError`."""
        ...
