"""Restricted Python-expression evaluator for CSP constraints.

User-authored YAML must not be able to execute arbitrary code, so we parse
each constraint to an AST, walk a small whitelist of node types, and reject
everything else (function calls, attribute access, comprehensions, lambdas).
That covers the constraint vocabulary scheduling-style problems need:
arithmetic, comparison (including chained), boolean compounds, ternary,
membership, and literal collections.
"""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable, Mapping
from typing import Any, Final

_BIN_OPS: Final[dict[type[ast.AST], Callable[[Any, Any], Any]]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_UNARY_OPS: Final[dict[type[ast.AST], Callable[[Any], Any]]] = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.Not: operator.not_,
}
_CMP_OPS: Final[dict[type[ast.AST], Callable[[Any, Any], bool]]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda left, right: left in right,
    ast.NotIn: lambda left, right: left not in right,
}

_ALLOWED_NODES: Final[tuple[type[ast.AST], ...]] = (
    ast.Expression,
    ast.Name,
    ast.Constant,
    ast.Load,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.List,
    ast.Tuple,
    ast.Set,
    ast.And,
    ast.Or,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.FloorDiv,
    ast.Mod,
    ast.USub,
    ast.UAdd,
    ast.Not,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
)


class ExpressionError(ValueError):
    """Raised when an expression can't be parsed or evaluated safely."""


class SafeExpression:
    """Pre-parsed restricted expression. Evaluate against a name → value mapping."""

    def __init__(self, source: str) -> None:
        self._source = source
        try:
            tree = ast.parse(source, mode="eval")
        except SyntaxError as exc:
            raise ExpressionError(f"invalid expression {source!r}: {exc.msg}") from None
        for node in ast.walk(tree):
            if not isinstance(node, _ALLOWED_NODES):
                raise ExpressionError(
                    f"disallowed node {type(node).__name__!r} in {source!r}"
                )
        self._tree = tree

    @property
    def source(self) -> str:
        return self._source

    def variables(self) -> set[str]:
        return {node.id for node in ast.walk(self._tree) if isinstance(node, ast.Name)}

    def evaluate(self, env: Mapping[str, Any]) -> Any:
        return self._eval(self._tree.body, env)

    def _eval(self, node: ast.AST, env: Mapping[str, Any]) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            try:
                return env[node.id]
            except KeyError:
                raise ExpressionError(
                    f"unknown variable {node.id!r} in {self._source!r}"
                ) from None
        if isinstance(node, ast.BinOp):
            return _BIN_OPS[type(node.op)](
                self._eval(node.left, env), self._eval(node.right, env)
            )
        if isinstance(node, ast.UnaryOp):
            return _UNARY_OPS[type(node.op)](self._eval(node.operand, env))
        if isinstance(node, ast.Compare):
            return self._eval_compare(node, env)
        if isinstance(node, ast.BoolOp):
            return self._eval_bool(node, env)
        if isinstance(node, ast.IfExp):
            chosen = node.body if self._eval(node.test, env) else node.orelse
            return self._eval(chosen, env)
        if isinstance(node, ast.List | ast.Tuple):
            return [self._eval(element, env) for element in node.elts]
        if isinstance(node, ast.Set):
            return {self._eval(element, env) for element in node.elts}
        raise ExpressionError(f"unsupported node {type(node).__name__} in {self._source!r}")

    def _eval_compare(self, node: ast.Compare, env: Mapping[str, Any]) -> bool:
        left = self._eval(node.left, env)
        for op_node, comparator in zip(node.ops, node.comparators, strict=True):
            right = self._eval(comparator, env)
            if not _CMP_OPS[type(op_node)](left, right):
                return False
            left = right
        return True

    def _eval_bool(self, node: ast.BoolOp, env: Mapping[str, Any]) -> bool:
        if isinstance(node.op, ast.And):
            return all(self._eval(value, env) for value in node.values)
        return any(self._eval(value, env) for value in node.values)


__all__ = ["ExpressionError", "SafeExpression"]
