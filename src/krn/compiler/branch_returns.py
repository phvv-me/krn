"""A `return` in a branch, rewritten before capture into one return at the end.

    if x != x:
        return x
    y = x * 2.0
    return y

The statements after an `if` that returns move into the arms that do not, so each path ends in its own `return`.
Each of those becomes an assignment to one result name, and the function returns that name as its last statement,
which is the shape capture takes. Where the function names one return type, each assignment carries it, so
`return 1` in one arm is a 1 of that type. The rewrite adds no IR node. A `return` inside a loop, a `with`, a `try` or a
`match`, and a `return` with no value, are left where they are, and capture refuses them by name.
"""

import ast
import copy
import functools
from collections.abc import Sequence

RESULT = "_returned"  # the name the result of a rewritten function is assigned to


def _returns_in(statement: ast.If) -> bool:
    """Whether an `if` holds a `return` in its arms, at any depth of `if`."""
    inner = (*statement.body, *statement.orelse)
    return any(isinstance(item, ast.Return) or (isinstance(item, ast.If) and _returns_in(item)) for item in inner)


def _always_returns(block: Sequence[ast.stmt]) -> bool:
    """Whether every path through a block ends in a `return` of a value, as its last statement."""
    match block[-1] if block else None:
        case ast.Return(value=value):
            return value is not None
        case ast.If(body=then, orelse=orelse):
            return _always_returns(then) and _always_returns(orelse)
    return False


def _arm(arm: Sequence[ast.stmt], rest: Sequence[ast.stmt]) -> list[ast.stmt]:
    """An arm of an `if` that returns; the statements after the `if` follow it where the arm does not return."""
    closed = _closed(arm)
    return closed if _always_returns(closed) else _closed([*arm, *copy.deepcopy(list(rest))])


def _closed(block: Sequence[ast.stmt]) -> list[ast.stmt]:
    """A block with the statements after an `if` that returns moved into the arms of that `if`."""
    for index, statement in enumerate(block):
        if isinstance(statement, ast.If) and _returns_in(statement):
            rest = block[index + 1 :]
            arms = ast.If(test=statement.test, body=_arm(statement.body, rest), orelse=_arm(statement.orelse, rest))
            return [*block[:index], ast.copy_location(arms, statement)]
    return list(block)


def _assigned(block: Sequence[ast.stmt], returns: ast.expr | None) -> list[ast.stmt]:
    """A block that always returns, with the `return` that ends each path an assignment to `RESULT`.

    The assignment carries the return annotation `returns` where that names one type, so `return 1` beside
    `return x` is a 1 of the type the function returns."""
    *head, last = block
    target = ast.Name(id=RESULT, ctx=ast.Store())
    match last:
        case ast.If(test=test, body=then, orelse=orelse):
            arms = ast.If(test=test, body=_assigned(then, returns), orelse=_assigned(orelse, returns))
            return [*head, ast.copy_location(arms, last)]
        case ast.Return(value=value) if isinstance(returns, ast.Name | ast.Attribute):
            typed = ast.AnnAssign(target=target, annotation=copy.deepcopy(returns), value=value, simple=1)
            return [*head, ast.copy_location(typed, last)]
        case ast.Return(value=value) if value is not None:
            return [*head, ast.copy_location(ast.Assign(targets=[target], value=value), last)]
    return list(block)


@functools.cache
def single(fn: ast.FunctionDef) -> ast.FunctionDef:
    """`fn` with one `return` as its last statement, where it returns from the arms of `if` statements; else `fn`."""
    closed = _closed(fn.body)
    if closed[-1] is fn.body[-1] or not _always_returns(closed):  # nothing moved, or a path with no value
        return fn
    body = _assigned(closed, fn.returns)
    if any(isinstance(node, ast.Return) for statement in body for node in ast.walk(statement)):
        return fn
    rewritten = copy.copy(fn)
    last = ast.Return(value=ast.Name(id=RESULT, ctx=ast.Load()))
    rewritten.body = [*body, ast.copy_location(last, fn.body[-1])]
    return ast.fix_missing_locations(rewritten)
