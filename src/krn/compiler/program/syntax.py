"""How the statements of a kernel change its names, and statements written to stand for one of them."""

import ast
import itertools
from collections.abc import Iterable, Iterator

from ..constants import LOAD
from ..whole.flow import bound_by, nodes_of, reads_of


def assigned(statement: ast.stmt) -> set[str]:
    """Every name that a statement binds, those of the statements inside it too but not of a function."""
    if isinstance(statement, ast.FunctionDef):
        return {statement.name}
    return set().union(*map(bound_by, ast.walk(statement)))


def assignment(name: str, made: ast.expr, at: ast.AST) -> ast.Assign:
    """`name = made`, placed where `at` is."""
    return placed(ast.Assign([ast.Name(name, ast.Store())], made), at)


def fold_of(source: ast.expr, fold: str, at: ast.AST, axis: int | None = None) -> ast.expr:
    """`source.fold(axis)`, placed where `at` is."""
    along = [] if axis is None else [ast.keyword("axis", ast.Constant(axis))]
    return placed(ast.Call(ast.Attribute(source, fold, LOAD), [], along), at)


def leaving(statement: ast.stmt) -> Iterator[ast.Break | ast.Continue | ast.Return]:
    """Each statement in `statement` that ends the loop, the pass or the kernel around it."""
    match statement:
        case ast.Break() | ast.Continue() | ast.Return():
            yield statement
        case ast.If(body=body, orelse=orelse):
            yield from itertools.chain.from_iterable(map(leaving, (*body, *orelse)))
        case ast.For() | ast.While():
            yield from (each for each in ast.walk(statement) if isinstance(each, ast.Return))


def looped(target: str, over: str, body: Iterable[ast.stmt], at: ast.AST) -> ast.For:
    """The loop `for target in over` around `body`, placed where `at` is."""
    loop = spelled(f"for {target} in {over}:\n    pass", at)
    assert isinstance(loop, ast.For)
    loop.body = [*body]
    return loop


def needs(statement: ast.stmt) -> set[str]:
    """The names that a definition reads, its own ones too where it may leave them as they were."""
    return reads_of(statement) | (set() if isinstance(statement, ast.Assign) else assigned(statement))


def pairs_of(statements: Iterable[ast.stmt]) -> Iterator[tuple[str, ast.expr]]:
    """Each name that `statements` give a value, beside what they give it."""
    for each in nodes_of(statements):
        match each:
            case ast.Assign(targets=[ast.Tuple(elts=targets)], value=ast.Tuple(elts=values)):
                pairs = zip(targets, values, strict=False)
            case ast.Assign(targets=targets, value=made):
                pairs = ((target, made) for target in targets)
            case _:
                continue
        yield from ((target.id, made) for target, made in pairs if isinstance(target, ast.Name))


def parsed(text: str, at: ast.AST) -> list[ast.stmt]:
    """The statements that `text` spells, placed where `at` is."""
    module = ast.parse(text)
    for each in ast.walk(module):
        ast.copy_location(each, at)
    return module.body


def placed[N: ast.AST](node: N, at: ast.AST) -> N:
    """`node` with each part of it that has no place yet placed where `at` is."""
    for each in ast.walk(node):
        if not hasattr(each, "lineno"):
            ast.copy_location(each, at)
    return node


def spelled(text: str, at: ast.AST) -> ast.stmt:
    """The one statement that `text` spells, placed where `at` is."""
    (statement,) = parsed(text, at)
    return statement
