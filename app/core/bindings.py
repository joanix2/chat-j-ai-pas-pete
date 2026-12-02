"""Analyse des liaisons de variables d'une grammaire contextuelle et ordre de décision.

Pour chaque production, calcule l'ordre dans lequel ses éléments sont décidés : un élément qui
*produit* une variable (`as v`, ou argument d'un paramètre de sortie `?x`) est décidé avant ceux
qui la *consomment*. À dépendances égales, l'ordre de lecture est conservé (tri topologique stable).
"""
from __future__ import annotations

from .constraints import CONSTRAINTS
from .grammar import Diagnostic, Grammar, Production, Symbol


def _uses_defs(grammar: Grammar, p: Production, s: Symbol, diags: list[Diagnostic]) -> tuple[set[str], set[str]]:
    uses: set[str] = set()
    defs: set[str] = set()
    if s.terminal:
        return uses, defs
    if s.provider:
        uses |= {a.value for a in s.args if a.kind == "var"}
        for w in s.where:
            uses |= {a.value for a in w.args if a.kind == "var"}
        if s.bind:
            defs.add(s.bind)
        return uses, defs
    params = grammar.rule_params(s.value)
    if s.value not in grammar.rules:
        return uses, defs  # signalé ailleurs (règle non définie)
    if len(params) != len(s.args):
        diags.append(Diagnostic("error", "ARITY", f"« {s.value} » attend {len(params)} argument(s), reçu "
                                f"{len(s.args)} (dans {p.id})", p.line, None, p.rule))
        return uses, defs
    for param, arg in zip(params, s.args):
        if param.out:
            if arg.kind != "var" or arg.attr:
                diags.append(Diagnostic("error", "OUT_ARG", f"L'argument du paramètre de sortie ?{param.name} de "
                                        f"« {s.value} » doit être une variable (dans {p.id})", p.line, None, p.rule))
            else:
                defs.add(arg.value)
        elif arg.kind == "var":
            uses.add(arg.value)
    return uses, defs


def analyze_bindings(grammar: Grammar) -> tuple[dict[str, tuple[int, ...]], list[Diagnostic]]:
    """(ordre de décision par production, diagnostics)."""
    diags: list[Diagnostic] = []
    orders: dict[str, tuple[int, ...]] = {}
    for p in grammar.productions():
        params = grammar.rule_params(p.rule)
        avail = {x.name for x in params if not x.out}
        outs = {x.name for x in params if x.out}
        info = [_uses_defs(grammar, p, s, diags) for s in p.symbols]

        definers: dict[str, int] = {}
        for i, (_, defs) in enumerate(info):
            for v in defs:
                if v in definers or v in avail:
                    diags.append(Diagnostic("error", "REBOUND", f"Variable « {v} » liée plusieurs fois dans {p.id}",
                                            p.line, None, p.rule))
                definers.setdefault(v, i)
        for name in sorted(outs - definers.keys()):
            diags.append(Diagnostic("error", "OUT_NOT_BOUND", f"Le paramètre de sortie ?{name} n'est pas lié par {p.id}",
                                    p.line, None, p.rule))
        for i, s in enumerate(p.symbols):
            for v in info[i][0]:
                if v not in avail and v not in definers:
                    diags.append(Diagnostic("error", "UNBOUND_VARIABLE", f"Variable « {v} » jamais liée dans {p.id}",
                                            p.line, None, p.rule))
            for w in s.where:
                if w.name not in CONSTRAINTS:
                    diags.append(Diagnostic("error", "UNKNOWN_CONSTRAINT", f"Contrainte inconnue « {w.name} » dans {p.id}",
                                            p.line, None, p.rule))

        order: list[int] = []
        remaining = list(range(len(p.symbols)))
        known = set(avail)
        while remaining:
            ready = next((i for i in remaining
                          if all(v in known or v not in definers or definers[v] == i for v in info[i][0])), None)
            if ready is None:
                diags.append(Diagnostic("error", "ORDER_CYCLE", f"Dépendances cycliques entre variables dans {p.id}",
                                        p.line, None, p.rule))
                order.extend(remaining)
                break
            remaining.remove(ready)
            order.append(ready)
            known |= info[ready][1]
        orders[p.id] = tuple(order)
    return orders, diags
