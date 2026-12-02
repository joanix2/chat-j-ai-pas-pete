"""Analyseur de la syntaxe de grammaires, fondé sur Lark.

    Rule ::= "terminal" NonTerminal | Autre -> Label [3] | ""        # [3] = poids par défaut
    Rule(a, ?b) ::= Sub(a, ?b) | @source.nom(a, "lit") as v where differs(a)
    @start Rule            symbole initial
    @collapse A B          nœuds AST remplacés par leur unique enfant
    @drop "(" ")"          terminaux absents de l'AST
    # commentaire

Le texte est découpé en blocs (une définition ou une directive, avec ses lignes de continuation),
chaque bloc étant analysé indépendamment : une erreur de syntaxe n'empêche donc pas de signaler
les erreurs des autres blocs. Les erreurs sont collectées (jamais levées).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from lark import Lark, Token, Tree
from lark.exceptions import UnexpectedCharacters, UnexpectedInput, UnexpectedToken

from .grammar import EPSILON, Arg, Diagnostic, Grammar, Param, Production, Symbol, Where

_LARK_GRAMMAR = r"""
definition_block: NAME params? DEFINE alternatives
params: "(" param ("," param)* ")"
param: QMARK? NAME
alternatives: alternative (BAR alternative)*
alternative: item*
item: STRING -> term
    | NAME args? -> ref
    | PROVIDER args? bind? where* -> provider
    | ARROW NAME -> label
    | "[" NUMBER "]" -> weight
bind: AS NAME
where: WHERE NAME "(" (arg ("," arg)*)? ")"
args: "(" arg ("," arg)* ")"
arg: NAME "." NAME -> attr_arg
   | NAME "(" NAME ")" -> fn_arg
   | NAME -> var_arg
   | STRING -> str_arg
   | NUMBER -> num_arg
directive_block: PROVIDER (NAME | STRING)*

DEFINE: "::=" | ":="
ARROW: "->"
BAR: "|"
QMARK: "?"
AS: "as"
WHERE: "where"
NAME: /[^\W\d]\w*/
PROVIDER: /@[^\W\d]\w*(\.[^\W\d]\w*)*/
STRING: /"(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*'/
NUMBER: /\d+(\.\d+)?/
COMMENT: /#[^\n]*/
%import common.WS
%ignore WS
%ignore COMMENT
"""

_LARK = Lark(_LARK_GRAMMAR, parser="lalr", start=["definition_block", "directive_block"],
             propagate_positions=True, maybe_placeholders=False)

_HEADER_RE = re.compile(r"^(?:@[A-Za-z_]\w*|\s*[^\W\d]\w*\s*(?:\([^)\n]*\))?\s*(?:::=|:=))")
_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", '"': '"', "'": "'"}
_FUNCTIONS = {"type", "name", "id", "kind", "text"}


@dataclass
class ParseResult:
    grammar: Grammar
    diagnostics: list[Diagnostic] = field(default_factory=list)


def _unescape(raw: str) -> str:
    return re.sub(r"\\(.)", lambda m: _ESCAPES.get(m.group(1), m.group(0)), raw[1:-1])


def _split_blocks(text: str) -> list[tuple[int, str]]:
    """(première ligne, texte) de chaque bloc ; les lignes sont conservées pour préserver les positions."""
    blocks: list[tuple[int, list[str]]] = []
    for no, line in enumerate(text.split("\n"), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            if blocks:
                blocks[-1][1].append(line)
            continue
        new_block = _HEADER_RE.match(line) or not (line[0].isspace() or line[0] == "|")
        if new_block or not blocks:
            blocks.append((no, [line]))
        else:
            blocks[-1][1].append(line)
    return [(no, "\n".join(lines)) for no, lines in blocks]


class _Builder:
    def __init__(self) -> None:
        self.grammar = Grammar()
        self.diags: list[Diagnostic] = []

    def error(self, line: int, col: int | None, msg: str, rule: str | None = None, code: str = "SYNTAX") -> None:
        self.diags.append(Diagnostic("error", code, msg, line, col, rule))

    # -- blocs ---------------------------------------------------------------
    def block(self, first_line: int, text: str) -> None:
        directive = text.lstrip().startswith("@") and not text.startswith((" ", "\t"))
        start = "directive_block" if directive else "definition_block"
        try:
            tree = _LARK.parse(text, start=start)
        except UnexpectedInput as e:
            self._syntax_error(e, first_line - 1, directive)
            return
        (self._directive if directive else self._definition)(tree, first_line - 1)

    def _syntax_error(self, e: UnexpectedInput, offset: int, directive: bool) -> None:
        if isinstance(e, UnexpectedCharacters):
            line, col, char = e.line + offset, e.column, e.char
            msg = "Chaîne non terminée" if char in "\"'" else f"Caractère inattendu {char!r}"
        else:
            assert isinstance(e, UnexpectedToken)
            tok = e.token
            line, col = (tok.line or 1) + offset, tok.column
            if tok.type == "$END":
                msg = "Fin de définition inattendue"
            elif "DEFINE" in (e.accepts or e.expected or ()):
                msg = f"Définition attendue (« Nom ::= ... »), trouvé {str(tok)!r}"
            else:
                msg = f"Élément inattendu {str(tok)!r}"
        self.error(line, col, msg)

    def _directive(self, tree: Tree, offset: int) -> None:
        head, *args = tree.children
        line = head.line + offset
        names = [a for a in args if a.type == "NAME"]
        strings = [a for a in args if a.type == "STRING"]
        g = self.grammar
        if head == "@start":
            if len(args) != 1 or not names:
                self.error(line, head.column, "@start attend un nom de règle")
            else:
                g.start = str(names[0])
        elif head == "@collapse":
            if not names or strings:
                self.error(line, head.column, "@collapse attend des noms de règles")
            g.collapse.update(map(str, names))
        elif head == "@drop":
            if not strings or names:
                self.error(line, head.column, "@drop attend des terminaux entre guillemets")
            g.drop.update(_unescape(s) for s in strings)
        else:
            self.diags.append(Diagnostic("error", "UNKNOWN_DIRECTIVE", f"Directive inconnue {head}",
                                         line, head.column))

    # -- définitions ---------------------------------------------------------
    def _definition(self, tree: Tree, offset: int) -> None:
        children = tree.children
        name_tok: Token = children[0]
        name = str(name_tok)
        i = 1
        params: tuple[Param, ...] = ()
        if isinstance(children[i], Tree) and children[i].data == "params":
            params = tuple(Param(str(p.children[-1]), len(p.children) == 2) for p in children[i].children)
            i += 1
        define: Token = children[i]
        alts: Tree = children[i + 1]
        g = self.grammar
        name_line = name_tok.line + offset
        if name in g.rules:
            self.diags.append(Diagnostic(
                "warning", "DUPLICATE_RULE", f"Règle « {name} » redéfinie : les alternatives sont fusionnées",
                name_line, name_tok.column, name))
        else:
            g.rules[name] = []
            g.rule_lines[name] = name_line
            g.params[name] = params
        existing = g.rules[name]
        marker: Token = define
        for child in alts.children:
            if isinstance(child, Token):  # BAR
                marker = child
                continue
            self._alternative(name, child, marker, offset, existing)

    def _alternative(self, rule: str, alt: Tree, marker: Token, offset: int, out: list[Production]) -> None:
        symbols: list[Symbol] = []
        label: str | None = None
        weight: float | None = None
        has_content = False
        ok = True
        line = marker.line + offset
        for item in alt.children:
            kind = item.data
            first = next(item.scan_values(lambda v: isinstance(v, Token)), marker)
            ipos = (first.line + offset, first.column)
            if kind in ("term", "ref", "provider") and (label is not None or weight is not None):
                self.error(*ipos, "Symbole après l'étiquette ou le poids", rule)
                ok = False
                continue
            has_content = True
            if kind == "term":
                value = _unescape(str(item.children[0]))
                if value:  # "" = ε
                    symbols.append(Symbol(value, True))
            elif kind == "ref":
                if str(item.children[0]) != EPSILON:
                    args = self._args(item.children[1], offset, rule) if len(item.children) > 1 else ()
                    symbols.append(Symbol(str(item.children[0]), False, args))
            elif kind == "provider":
                sym = self._provider(item, offset, rule)
                if sym is None:
                    ok = False
                else:
                    symbols.append(sym)
            elif kind == "label":
                label = str(item.children[1])
            elif kind == "weight":
                weight = float(item.children[0])
        if has_content and ok:
            out.append(Production(rule, len(out), tuple(symbols), label, line, weight))
        elif not has_content:
            self.error(line, marker.column, 'Alternative vide : écrire "" (ou ε) pour une production vide', rule)

    def _provider(self, item: Tree, offset: int, rule: str) -> Symbol | None:
        tok: Token = item.children[0]
        path = str(tok)[1:]
        pos = (tok.line + offset, tok.column)
        if "." not in path:
            self.error(*pos, f"Fournisseur « @{path} » : forme attendue @source.nom", rule)
            return None
        args: tuple[Arg, ...] = ()
        bind: str | None = None
        wheres: list[Where] = []
        for c in item.children[1:]:
            if c.data == "args":
                args = self._args(c, offset, rule)
            elif c.data == "bind":
                bind = str(c.children[1])
            else:
                wargs = tuple(self._arg(a, offset, rule) for a in c.children[2:])
                wheres.append(Where(str(c.children[1]), wargs))
        return Symbol(path, False, args, True, bind, tuple(wheres))

    def _args(self, tree: Tree, offset: int, rule: str) -> tuple[Arg, ...]:
        return tuple(self._arg(a, offset, rule) for a in tree.children)

    def _arg(self, a: Tree, offset: int, rule: str) -> Arg:
        kind = a.data
        if kind == "var_arg":
            name = str(a.children[0])
            if len(name) > 1 and name.isupper():  # constante de type : @input.values(INTEGER)
                return Arg("lit", name)
            return Arg("var", name)
        if kind == "attr_arg":
            return Arg("var", str(a.children[0]), str(a.children[1]))
        if kind == "fn_arg":
            fn, var = a.children
            if str(fn) not in _FUNCTIONS:
                self.error(fn.line + offset, fn.column, f"Fonction inconnue « {fn}(...) »", rule)
            return Arg("var", str(var), str(fn))
        if kind == "str_arg":
            return Arg("lit", _unescape(str(a.children[0])))
        text = str(a.children[0])
        return Arg("lit", float(text) if "." in text else int(text))


def parse_grammar(text: str) -> ParseResult:
    builder = _Builder()
    for first_line, block in _split_blocks(text):
        builder.block(first_line, block)
    builder.diags.sort(key=lambda d: (d.line or 0, d.column or 0))
    return ParseResult(builder.grammar, builder.diags)
