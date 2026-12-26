"""Ways to write a program again that Python cannot tell apart, so that none of them may change what krn makes of it."""

import ast
from collections.abc import Callable, Mapping

COMPARED: Mapping[type[ast.cmpop], type[ast.cmpop]] = {
    ast.Eq: ast.Eq,
    ast.Gt: ast.Lt,
    ast.GtE: ast.LtE,
    ast.Lt: ast.Gt,
    ast.LtE: ast.GtE,
    ast.NotEq: ast.NotEq,
}

type Rewrite = Callable[[ast.AST], ast.AST | list[ast.stmt] | None]


class _Everywhere(ast.NodeTransformer):
    """Applies a rewrite to every node of a program, inside out."""

    def __init__(self, rewrite: Rewrite) -> None:
        self.rewrite = rewrite

    def visit(self, node: ast.AST) -> ast.AST | list[ast.stmt]:
        self.generic_visit(node)
        return self.rewrite(node) or node


def _chained(node: ast.AST) -> ast.AST | None:
    """`x[i][j]` for `x[i, j]`."""
    match node:
        case ast.Subscript(value=ast.Name() as base, slice=ast.Tuple(elts=[first, *others]), ctx=context) if not any(
            isinstance(each, ast.Slice | ast.Constant) for each in (first, *others)
        ):
            rest = ast.Tuple(others, ast.Load()) if len(others) > 1 else others[0]
            return ast.Subscript(ast.Subscript(base, first, ast.Load()), rest, context)
    return None


def _commuted(node: ast.AST) -> ast.AST | None:
    """`b + a` for `a + b`, and `b * a` for `a * b`."""
    match node:
        case ast.BinOp(left=left, op=ast.Add() | ast.Mult() as made, right=right):
            return ast.BinOp(right, made, left)
    return None


def _flipped(node: ast.AST) -> ast.AST | None:
    """`b > a` for `a < b`."""
    match node:
        case ast.Compare(left=left, ops=[made], comparators=[right]) if type(made) in COMPARED:
            return ast.Compare(right, [COMPARED[type(made)]()], [left])
    return None


def _measured(node: ast.AST) -> ast.AST | None:
    """`len(x)` for `x.shape[0]`."""
    match node:
        case ast.Subscript(value=ast.Attribute(value=base, attr="shape"), slice=ast.Constant(value=0)):
            return ast.Call(ast.Name("len", ast.Load()), [base], [])
    return None


def _named(node: ast.AST) -> list[ast.stmt] | None:
    """`made = a + b` and then `out[i] = made` for `out[i] = a + b`."""
    match node:
        case ast.Assign(targets=[ast.Subscript()] as targets, value=ast.BinOp() | ast.Call() as value):
            name = f"made_{targets[0].lineno}_{targets[0].col_offset}"
            return [ast.Assign([ast.Name(name, ast.Store())], value), ast.Assign(targets, ast.Name(name, ast.Load()))]
    return None


def _spelled(node: ast.AST) -> ast.AST | None:
    """`a = a + b` for `a += b`."""
    match node:
        case ast.AugAssign(target=ast.Name() | ast.Subscript() as target, op=made, value=value):
            now = ast.parse(ast.unparse(target), mode="eval").body
            return ast.Assign([target], ast.BinOp(now, made, value))
    return None


def _started(node: ast.AST) -> ast.AST | None:
    """`range(0, n)` for `range(n)`."""
    match node:
        case ast.Call(func=ast.Name(id="range") as function, args=[stop]):
            return ast.Call(function, [ast.Constant(0), stop], [])
    return None


def _turned(node: ast.AST) -> ast.AST | None:
    """`if not a:` with its branches exchanged for `if a:`."""
    match node:
        case ast.If(test=test, body=body, orelse=[*orelse]) if orelse and not isinstance(orelse[0], ast.If):
            return ast.If(ast.UnaryOp(ast.Not(), test), orelse, body)
    return None


def _unused(node: ast.AST) -> ast.AST | None:
    """A loop that also sets a name nobody reads."""
    match node:
        case ast.For(target=target, iter=loop, body=body, orelse=orelse):
            return ast.For(target, loop, [*ast.parse("unused = 0.0").body, *body], orelse)
    return None


REWRITES: Mapping[str, Rewrite] = {
    "chained": _chained,
    "commuted": _commuted,
    "flipped": _flipped,
    "measured": _measured,
    "named": _named,
    "spelled": _spelled,
    "started": _started,
    "turned": _turned,
    "unused": _unused,
}


def rewritten(body: str) -> dict[str, str]:
    """A program in each other way that applies to it, by the name of the rewrite."""
    made: dict[str, str] = {}
    for name, rewrite in REWRITES.items():
        tree = ast.parse(body)
        _Everywhere(rewrite).visit(tree)
        made[name] = ast.unparse(ast.fix_missing_locations(tree))
    return {name: text for name, text in made.items() if text != ast.unparse(ast.parse(body))}
