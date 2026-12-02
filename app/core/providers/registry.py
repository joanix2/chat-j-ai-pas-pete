"""Registre des fournisseurs et contexte de dérivation (sources + cache de résolution)."""
from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

from .base import Candidate, ProviderContext, ProviderError, SymbolProvider


class ProviderRegistry:
    def __init__(self) -> None:
        self._providers: dict[str, SymbolProvider] = {}

    def register(self, provider: SymbolProvider) -> None:
        self._providers[provider.path] = provider

    def get(self, path: str) -> SymbolProvider:
        try:
            return self._providers[path]
        except KeyError:
            raise ProviderError(f"fournisseur inconnu « @{path} »") from None

    def __contains__(self, path: str) -> bool:
        return path in self._providers

    def paths(self) -> list[str]:
        return sorted(self._providers)

    def describe(self) -> list[dict[str, Any]]:
        return [{"path": p.path, "params": list(p.params), "description": p.description}
                for p in map(self._providers.get, self.paths()) if p]


def default_registry() -> ProviderRegistry:
    """Registre standard : les fournisseurs relationnels sont une extension, pas le noyau."""
    from .input import register_input
    from .relational import register_relational

    registry = ProviderRegistry()
    register_relational(registry)
    register_input(registry)
    return registry


class Context:
    """Contexte de dérivation : registre, sources externes et cache de résolution.

    Les fournisseurs sont déterministes pour des sources et arguments identiques ; le cache évite
    de les rappeler lors du calcul des actions disponibles. Créer un nouveau `Context` si les
    sources changent.
    """

    def __init__(self, sources: Mapping[str, Any] | None = None, registry: ProviderRegistry | None = None,
                 limit: int = 200):
        if limit < 1:
            raise ValueError("limit >= 1 requis")
        self.sources: dict[str, Any] = dict(sources or {})
        self.registry = registry or default_registry()
        self.limit = limit
        self._cache: dict[tuple[str, tuple], list[Candidate]] = {}

    def resolve(self, path: str, arguments: Sequence[Any], variables: Mapping[str, Any] | None = None) -> list[Candidate]:
        provider = self.registry.get(path)
        if len(arguments) != len(provider.params):
            raise ProviderError(f"@{path} attend {len(provider.params)} argument(s), reçu {len(arguments)}")
        key = (path, tuple(a.id if isinstance(a, Candidate) else repr(a) for a in arguments))
        cached = self._cache.get(key)
        if cached is None:
            pctx = ProviderContext(self.sources, self.limit, variables or {})
            cached = list(provider.resolve(pctx, list(arguments)))[: self.limit]
            ids = [c.id for c in cached]
            if len(set(ids)) != len(ids):
                raise ProviderError(f"@{path} a retourné des identifiants de candidats dupliqués")
            self._cache[key] = cached
        return cached
