"""Analyse statique d'une grammaire : productivité, accessibilité, récursivité, profondeurs minimales."""
from __future__ import annotations

import math
from typing import Any

import networkx as nx

from .bindings import analyze_bindings
from .grammar import Diagnostic, Grammar, Production

INF = math.inf


class GrammarAnalysis:
    """Résultats d'analyse. Les références non définies sont traitées comme non productives.

    Les symboles dynamiques (fournisseurs) comptent comme des feuilles : la productivité « statique »
    suppose que chaque fournisseur retourne au moins un candidat ; les impasses réelles sont détectées
    par le moteur dans le contexte.
    """

    def __init__(self, grammar: Grammar, start: str | None):
        self._rules = grammar.rules
        self.start = start
        self.min_depth = self._compute_min_depth()
        self.productive = {r for r, d in self.min_depth.items() if d < INF}
        self.reach = self._compute_reach()
        self.reachable = self._compute_reachable(start)
        self.recursive_rules = {r for r in self._rules if r in self.reach[r]}
        self._tables: dict[int, dict[str, list[float]]] = {}
        n = max(len(self._rules), 1)
        table = self.min_nodes_table(n)
        self.min_nodes = {r: table[r][n] for r in self._rules}
        self.min_decisions = self._compute_min_decisions()
        self.orders, self.binding_diagnostics = analyze_bindings(grammar)

    def _nonterminals(self, p: Production) -> list[str]:
        return [s.value for s in p.symbols if s.is_rule]

    def _compute_min_decisions(self) -> dict[str, float]:
        """Nombre minimal de décisions (productions + choix de candidats) pour dériver chaque règle."""
        md: dict[str, float] = {r: INF for r in self._rules}
        changed = True
        while changed:
            changed = False
            for rule, prods in self._rules.items():
                for p in prods:
                    cost = 1 + sum(md.get(s.value, INF) if s.is_rule else (1 if s.provider else 0)
                                   for s in p.symbols)
                    if cost < md[rule]:
                        md[rule] = cost
                        changed = True
        return md

    def _compute_min_depth(self) -> dict[str, float]:
        """Hauteur minimale (en arêtes) d'un arbre de dérivation enraciné en chaque règle."""
        md: dict[str, float] = {r: INF for r in self._rules}
        changed = True
        while changed:
            changed = False
            for rule, prods in self._rules.items():
                for p in prods:
                    if not p.symbols:
                        d: float = 0
                    else:
                        d = 1 + max((md.get(n, INF) for n in self._nonterminals(p)), default=0)
                    if d < md[rule]:
                        md[rule] = d
                        changed = True
        return md

    def _compute_reach(self) -> dict[str, set[str]]:
        """Règles atteignables en au moins une étape depuis chaque règle."""
        direct = {r: {n for p in prods for n in self._nonterminals(p) if n in self._rules}
                  for r, prods in self._rules.items()}
        graph = nx.DiGraph()
        graph.add_nodes_from(self._rules)
        graph.add_edges_from((r, n) for r, targets in direct.items() for n in targets)
        return {r: {n for t in direct[r] for n in nx.descendants(graph, t) | {t}} for r in self._rules}

    def _compute_reachable(self, start: str | None) -> set[str]:
        if start is None or start not in self._rules:
            return set()
        return {start} | self.reach[start]

    def min_nodes_table(self, max_depth: int) -> dict[str, list[float]]:
        """table[r][h] = nombre minimal de nœuds d'un arbre de racine r et de hauteur <= h.

        Sert à décider exactement si une dérivation partielle peut encore être terminée
        sous les limites de profondeur et de nœuds.
        """
        cached = self._tables.get(max_depth)
        if cached is not None:
            return cached
        table: dict[str, list[float]] = {r: [INF] * (max_depth + 1) for r in self._rules}
        for h in range(max_depth + 1):
            for rule, prods in self._rules.items():
                best = INF
                for p in prods:
                    if not p.symbols:
                        cost: float = 1
                    elif h == 0:
                        continue
                    else:
                        cost = 1
                        for s in p.symbols:
                            cost += 1 if s.leaf else (table[s.value][h - 1] if s.value in table else INF)
                    best = min(best, cost)
                table[rule][h] = best
        self._tables[max_depth] = table
        return table


def _unit_cycles(grammar: Grammar) -> list[list[str]]:
    """Cycles A =>+ A sans consommer de symbole (productions d'unité ou à base de règles annulables)."""
    nullable: set[str] = set()
    changed = True
    while changed:
        changed = False
        for rule, prods in grammar.rules.items():
            if rule not in nullable and any(all(s.is_rule and s.value in nullable for s in p.symbols) for p in prods):
                nullable.add(rule)
                changed = True
    graph = nx.DiGraph()
    for rule, prods in grammar.rules.items():
        for p in prods:
            for i, s in enumerate(p.symbols):
                rest = p.symbols[:i] + p.symbols[i + 1:]
                if s.is_rule and s.value in grammar.rules and all(o.is_rule and o.value in nullable for o in rest):
                    graph.add_edge(rule, s.value)
    return [sorted(c) for c in nx.strongly_connected_components(graph)
            if len(c) > 1 or any(graph.has_edge(n, n) for n in c)]


def validate(grammar: Grammar, start: str | None, analysis: GrammarAnalysis, registry: Any = None) -> list[Diagnostic]:
    diags: list[Diagnostic] = []
    if not grammar.rules:
        diags.append(Diagnostic("error", "EMPTY_GRAMMAR", "La grammaire ne contient aucune règle"))
        return diags

    for p in grammar.productions():
        for s in p.symbols:
            if s.is_rule and s.value not in grammar.rules:
                diags.append(Diagnostic("error", "UNDEFINED_RULE",
                                        f"Règle non définie « {s.value} » (référencée dans {p.rule})",
                                        p.line, None, p.rule))
            elif s.provider and registry is not None:
                if s.value not in registry:
                    diags.append(Diagnostic("error", "UNKNOWN_PROVIDER", f"Fournisseur inconnu « @{s.value} » dans {p.id}",
                                            p.line, None, p.rule))
                elif len(s.args) != len(registry.get(s.value).params):
                    diags.append(Diagnostic("error", "ARITY", f"@{s.value} attend {len(registry.get(s.value).params)} "
                                            f"argument(s), reçu {len(s.args)} (dans {p.id})", p.line, None, p.rule))
    diags.extend(analysis.binding_diagnostics)
    for name in sorted(grammar.collapse - grammar.rules.keys()):
        diags.append(Diagnostic("warning", "UNKNOWN_COLLAPSE", f"@collapse : règle inconnue « {name} »"))
    for cycle in _unit_cycles(grammar):
        diags.append(Diagnostic("warning", "CYCLE", f"Cycle de dérivation sans consommation : {' -> '.join(cycle)}",
                                grammar.rule_lines.get(cycle[0]), None, cycle[0]))

    if start is None or start not in grammar.rules:
        diags.append(Diagnostic("error", "UNKNOWN_START", f"Symbole initial inconnu « {start} »"))
        return diags

    for rule in grammar.rules:
        line = grammar.rule_lines.get(rule)
        if rule not in analysis.productive:
            if rule == start:
                diags.append(Diagnostic("error", "NON_PRODUCTIVE_START",
                                        f"Le symbole initial « {rule} » n'a aucune dérivation finie",
                                        line, None, rule))
            else:
                diags.append(Diagnostic("warning", "NON_PRODUCTIVE",
                                        f"Règle non productive « {rule} » : aucune dérivation finie",
                                        line, None, rule))
        if rule not in analysis.reachable:
            diags.append(Diagnostic("warning", "UNREACHABLE",
                                    f"Règle « {rule} » inaccessible depuis « {start} »", line, None, rule))

    if start in analysis.productive:
        diags.append(Diagnostic(
            "info", "MIN_DEPTH",
            f"Symbole initial « {start} » : profondeur minimale {analysis.min_depth[start]}, "
            f"{analysis.min_nodes[start]} nœud(s) minimum",
            grammar.rule_lines.get(start), None, start))
    return diags


def check_derivation_tree(
    grammar: Grammar,
    tree: dict[str, Any],
    start: str | None = None,
    max_depth: int | None = None,
    max_nodes: int | None = None,
) -> list[str]:
    """Vérifie qu'un arbre est complet et conforme à la grammaire. Retourne la liste des problèmes."""
    problems: list[str] = []
    if start is not None and tree["name"] != start:
        problems.append(f"racine « {tree['name']} » != symbole initial « {start} »")
    count = 0
    stack = [tree]
    while stack:
        n = stack.pop()
        count += 1
        if max_depth is not None and n["depth"] > max_depth:
            problems.append(f"nœud {n['id']} : profondeur {n['depth']} > {max_depth}")
        if n["type"] in ("terminal", "dynamic"):
            if n["children"]:
                problems.append(f"feuille {n['id']} avec des enfants")
            if n["type"] == "dynamic" and n.get("candidate") is None:
                problems.append(f"symbole dynamique {n['id']} ({n['name']}) sans candidat")
            continue
        pid = n["production"]
        if pid is None:
            problems.append(f"nœud {n['id']} ({n['name']}) non développé")
            continue
        try:
            prod = grammar.production(pid)
        except KeyError:
            problems.append(f"nœud {n['id']} : production inconnue {pid}")
            continue
        if prod.rule != n["name"]:
            problems.append(f"nœud {n['id']} : production {pid} n'appartient pas à {n['name']}")
            continue
        kids = n["children"]
        if len(kids) != len(prod.symbols) or any(
            k["type"] != ("nonterminal" if s.is_rule else s.kind) or k["name"] != s.value
            for k, s in zip(kids, prod.symbols)
        ):
            problems.append(f"nœud {n['id']} : enfants non conformes à {pid}")
            continue
        stack.extend(kids)
    if max_nodes is not None and count > max_nodes:
        problems.append(f"{count} nœuds > {max_nodes}")
    return problems
