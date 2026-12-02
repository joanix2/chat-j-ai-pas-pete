"""Fournisseurs de symboles dynamiques : contrat générique, indépendant de SQL."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence


class ProviderError(RuntimeError):
    """Erreur de résolution d'un fournisseur (source absente, argument invalide...)."""


@dataclass(frozen=True, eq=False)
class Candidate:
    """Symbole concret proposé par un fournisseur ; sérialisable en JSON.

    `kind` : catégorie sémantique (`table`, `attribute`, `comparator`, ...). `type` : type de
    données associé (`INTEGER`, `TEXT`, `RELATION`...). `text` : forme sérialisée dans
    l'expression (`None` = `name`, `""` = symbole silencieux, sans rendu).
    """

    id: str
    name: str
    kind: str = "value"
    type: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    description: str = ""
    text: str | None = None

    @property
    def surface(self) -> str:
        return self.name if self.text is None else self.text

    def attr(self, name: str) -> Any:
        if name in ("id", "name", "kind", "type", "text"):
            return self.surface if name == "text" else getattr(self, name)
        if name in self.metadata:
            return self.metadata[name]
        raise ProviderError(f"attribut inconnu « {name} » pour le candidat {self.id}")

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "kind": self.kind, "type": self.type,
                "text": self.surface, "description": self.description, "metadata": dict(self.metadata)}

    def __repr__(self) -> str:
        return f"Candidate({self.id!r})"


@dataclass(frozen=True)
class ProviderContext:
    """Ce qu'un fournisseur peut lire : sources externes, limite de candidats, variables liées."""

    sources: Mapping[str, Any]
    limit: int
    variables: Mapping[str, Any] = field(default_factory=dict)

    def source(self, name: str) -> Any:
        try:
            return self.sources[name]
        except KeyError:
            raise ProviderError(f"source « {name} » non disponible dans ce contexte") from None


class SymbolProvider(Protocol):
    path: str  # `source.nom`
    params: tuple[str, ...]
    description: str

    def resolve(self, context: ProviderContext, arguments: Sequence[Any]) -> list[Candidate]:
        """Ensemble fini, déterministe et ordonné de candidats (au plus `context.limit`)."""
        ...


def ref_name(value: Any) -> str:
    """Nom d'un argument qui peut être un candidat ou une chaîne."""
    return value.name if isinstance(value, Candidate) else str(value)
