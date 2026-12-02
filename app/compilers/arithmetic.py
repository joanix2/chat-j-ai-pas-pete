"""Évaluation d'un AST arithmétique issu de `examples/arithmetic_input.bnf` (BinOp / Literal)."""
from __future__ import annotations

from decimal import Decimal, DivisionByZero, InvalidOperation
from typing import Any

from .base import CompileError

_OPS = {"ADD": ("+", lambda a, b: a + b), "SUB": ("-", lambda a, b: a - b),
        "MUL": ("*", lambda a, b: a * b), "DIV": ("/", lambda a, b: a / b)}


def is_arithmetic(ast: dict[str, Any] | None) -> bool:
    return bool(ast) and ast.get("type") in ("BinOp", "Literal")


def _number(token: dict[str, Any]) -> Decimal:
    cand = token.get("candidate") or {}
    value = (cand.get("metadata") or {}).get("value", token.get("value"))
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise CompileError(f"valeur numérique invalide : {value!r}") from None


def _eval(node: dict[str, Any]) -> tuple[Decimal, str]:
    kind = node.get("type")
    kids = node.get("children") or []
    if kind == "Literal" and len(kids) == 1:
        v = _number(kids[0])
        return v, format(v.normalize(), "f")
    if kind == "BinOp" and len(kids) == 3:
        a, b = _number(kids[0]), _number(kids[2])
        name = ((kids[1].get("candidate") or {}).get("name")) or ""
        if name not in _OPS:
            raise CompileError(f"opérateur arithmétique inconnu : {name!r}")
        symbol, fn = _OPS[name]
        try:
            r = fn(a, b)
        except (DivisionByZero, InvalidOperation):
            raise CompileError("division par zéro") from None
        return r, f"{format(a.normalize(), 'f')} {symbol} {format(b.normalize(), 'f')}"
    raise CompileError(f"AST arithmétique non reconnu : {kind}")


def evaluate(ast: dict[str, Any]) -> dict[str, Any]:
    value, expr = _eval(ast)
    out: Any = int(value) if value == value.to_integral_value() else float(value)
    return {"target": "arithmetic", "expression": expr, "value": out, "text": f"{expr} = {out}"}
