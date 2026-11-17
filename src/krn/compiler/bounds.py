"""Proofs that a kernel `while` loop finishes, read from its source.

A loop finishes when one integer counter in its test moves toward a bound on every pass, and the body keeps that bound.
The proof reads the source, so a short-circuit `and` still bounds the loop: `i < n and load(v, i)` stops at `n` whatever
the call returns. Each form moves the counter exactly once per pass, at the top level of the body:

- a rising counter `c < b` moved by `c += 1`;
- a falling counter `c > b` moved by `c -= 1`, or halved by `c //= k` (k >= 2) or `c >>= k` (k >= 1) when `b` is a
  constant the counter cannot pass: 0 for `>`, and 1 for `>=`.

A unit step cannot wrap the counter, because the comparison has already converted the bound to the counter's type. A
`continue` of the loop may follow the step, never precede it, since it would skip the step. A step of any other size,
a counter assigned under an `if`, a `continue` ahead of the step, and a bound the test or the body changes are refused.
"""

import ast
from collections import Counter
from collections.abc import Iterator, Sequence

from .loop_exits import exits

FLIPPED: dict[type[ast.cmpop], type[ast.cmpop]] = {
    ast.Lt: ast.Gt,
    ast.Gt: ast.Lt,
    ast.LtE: ast.GtE,
    ast.GtE: ast.LtE,
}
_MOVE_RULE = "the body must move the counter once per pass, at its top level, by one, or halve it toward the bound"


def unbounded_reason(test: ast.expr, body: Sequence[ast.stmt], integers: frozenset[str]) -> str | None:
    """Why a `while` loop with this test and body may never finish, or None when one counter proves that it does.

    `integers` names the integer locals of the kernel, the only names a counter can be.
    """
    stores = _stores((ast.Expr(test), *body))
    bounds = [bound for conjunct in _conjuncts(test) if (bound := _bound(conjunct, stores, integers)) is not None]
    if not bounds:
        return "no test compares an integer counter with a bound that the body leaves alone"
    if any(_moves(counter, op, bound, body, stores) for counter, op, bound in bounds):
        return None
    if any(isinstance(exit_, ast.Continue) for exit_ in exits(body)):
        return f"{_MOVE_RULE}, before every `continue`"
    return _MOVE_RULE


def _stores(statements: Sequence[ast.stmt]) -> Counter[str]:
    """How often each name is assigned by the test and the body, in nested statements too."""
    return Counter(
        node.id
        for statement in statements
        for node in ast.walk(statement)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    )


def _conjuncts(test: ast.expr) -> Iterator[ast.expr]:
    """The operands of a chain of `and`. One that bounds the loop bounds it, whatever the others do."""
    match test:
        case ast.BoolOp(op=ast.And(), values=values):
            for value in values:
                yield from _conjuncts(value)
        case _:
            yield test


def _bound(
    test: ast.expr, stores: Counter[str], integers: frozenset[str]
) -> tuple[str, type[ast.cmpop], ast.expr] | None:
    """The counter, its comparison and its bound, for a test that compares an integer local with a fixed value."""
    match test:
        case ast.Compare(left=ast.Name(id=name), ops=[op], comparators=[bound]) if name in integers:
            return (name, type(op), bound) if _fixed(bound, stores) else None
        case ast.Compare(left=bound, ops=[op], comparators=[ast.Name(id=name)]) if name in integers:
            return (name, FLIPPED.get(type(op), type(op)), bound) if _fixed(bound, stores) else None
    return None


def _fixed(expr: ast.expr, stores: Counter[str]) -> bool:
    """Whether an expression keeps its value through the loop: constants, names the body does not assign, and shapes."""
    match expr:
        case ast.Constant():
            return True
        case ast.Name(id=name):
            return stores[name] == 0
        case ast.Attribute(value=value, attr="shape"):
            return _fixed(value, stores)
        case ast.Subscript(value=ast.Attribute(attr="shape") as shape, slice=ast.Constant()):
            return _fixed(shape, stores)
        case ast.BinOp(left=left, right=right):
            return _fixed(left, stores) and _fixed(right, stores)
        case ast.UnaryOp(operand=operand):
            return _fixed(operand, stores)
    return False


def _moves(counter: str, op: type[ast.cmpop], bound: ast.expr, body: Sequence[ast.stmt], stores: Counter[str]) -> bool:
    """Whether the body moves the counter once per pass, at its top level, toward the bound and never past it, with no
    `continue` of this loop ahead of the step."""
    steps = [
        (position, step) for position, statement in enumerate(body) if (step := _step(statement, counter)) is not None
    ]
    if stores[counter] != 1 or len(steps) != 1:
        return False
    ((position, (operator, amount)),) = steps
    if any(isinstance(exit_, ast.Continue) for exit_ in exits(body[:position])):
        return False
    match op:
        case ast.Lt:
            return operator is ast.Add and amount == 1
        case ast.Gt:
            return (operator is ast.Sub and amount == 1) or _halves(operator, amount, bound, least=0)
        case ast.GtE:
            return _halves(operator, amount, bound, least=1)
    return False


def _step(statement: ast.stmt, counter: str) -> tuple[type[ast.operator], int] | None:
    """The operator and constant with which a statement moves the counter, as `c op= k` or `c = c op k`."""
    match statement:
        case ast.AugAssign(target=ast.Name(id=name), op=operator, value=ast.Constant(value=int(amount))) if (
            name == counter
        ):
            return type(operator), amount
        case ast.Assign(
            targets=[ast.Name(id=name)],
            value=ast.BinOp(left=ast.Name(id=source), op=operator, right=ast.Constant(value=int(amount))),
        ) if name == source == counter:
            return type(operator), amount
    return None


def _halves(operator: type[ast.operator], amount: int, bound: ast.expr, *, least: int) -> bool:
    """Whether a counter that divides or shifts down stops at a constant bound it cannot pass, `least` or above."""
    halving = (operator is ast.FloorDiv and amount >= 2) or (operator is ast.RShift and amount >= 1)
    return halving and isinstance(bound, ast.Constant) and isinstance(bound.value, int) and bound.value >= least
