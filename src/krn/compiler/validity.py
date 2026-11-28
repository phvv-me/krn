"""Which lanes of a tile exist.

A tile is read at a position that may run past the edge of its tensor. Those lanes read as zero, which is the visible
value, but they are *invalid*: an elementwise operation is invalid where any operand is, a reduction skips them (an
invalid lane is neutral for `max`, `min`, `sum` and `prod` alike, which zero is for the last two only), a matrix product
counts them as zero, and a store leaves them alone. This module finds the tile variables that can hold such lanes, so
the printed kernel keeps a validity byte for those and for nothing else.
"""

import dataclasses
from collections.abc import Iterator, Mapping
from functools import cache

from .._internals import operation
from .._internals.dataclass import value
from ..errors import Span
from .dtypes import PY_INT
from .ir import (
    Accumulate,
    Binary,
    Blocked,
    Cast,
    Dim,
    Expr,
    For,
    FromFragment,
    If,
    Intrinsic,
    Kernel,
    Local,
    Math,
    Pad,
    Raise,
    Reduce,
    Reduction,
    Select,
    Serves,
    Stmt,
    TileAssign,
    TileLoad,
    Transpose,
    Try,
    Unary,
    Var,
    While,
    inlined,
    is_elementwise,
)


def lane_exchange(node: Intrinsic) -> bool:
    """Whether an intrinsic reads the values of other lanes, which every lane of its group must reach together."""
    return operation.is_collective(node.name)


def walk(body: tuple[Stmt, ...]) -> Iterator[Stmt]:
    """Every statement of `body`, the nested ones too."""
    for statement in body:
        yield statement
        match statement:
            case For(body=inner) | While(body=inner):
                yield from walk(inner)
            case If(then=then, orelse=orelse):
                yield from walk(then)
                yield from walk(orelse)
            case Try(body=body, handlers=handlers, orelse=orelse, final=final):
                yield from walk(body)
                for handler in handlers:
                    yield from walk(handler.body)
                yield from walk(orelse)
                yield from walk(final)


@cache
def _field_names(kind: type[Expr | Stmt]) -> tuple[str, ...]:
    """The fields of a node class, read once: the passes ask for the children of millions of nodes."""
    return tuple(field.name for field in dataclasses.fields(kind))


def children(e: Expr | Stmt) -> Iterator[Expr]:
    for name in _field_names(type(e)):
        value = getattr(e, name)
        if isinstance(value, Expr):
            yield value
        elif isinstance(value, tuple):
            yield from (v for v in value if isinstance(v, Expr))


def can_be_invalid(e: Expr, masked: frozenset[str] | set[str]) -> bool:
    """Whether `e` can have an invalid lane, given the tile variables known to. A count's lanes are the rows of its
    operand: a row past the operand's valid box is invalid, while a logical row with no valid lane along the axis is
    still valid, so that it can be reported as an empty row."""
    match e:
        case TileLoad(slices=slices) if all(each.inside for each in slices):
            return False
        case TileLoad():
            return True
        case Var(name=name):
            return name in masked
        case Reduce(op=Reduction.COUNT, operand=operand):
            return can_be_invalid(operand, masked)
        case Blocked(template="mean") | Pad():
            return False  # a pad's lanes are all valid: the frame and the operand's invalid lanes hold the fill
        case FromFragment():
            return False  # its values are a thread's registers, and a fragment read of an invalid lane is refused
        case Local():
            return can_be_invalid(inlined(e), masked)
    return any(can_be_invalid(child, masked) for child in children(e))


def masked_tiles(kernel: Kernel) -> frozenset[str]:
    """The tile variables that can hold invalid lanes: those assigned a value that can, to a fixed point."""
    masked: set[str] = set()
    grown = True
    while grown:
        grown = False
        for statement in walk(kernel.body):
            match statement:
                case TileAssign(var=var, value=value) if can_be_invalid(value, masked):
                    grown |= var.name not in masked
                    masked.add(var.name)
                case Accumulate(acc=acc, lhs=lhs, rhs=rhs) if can_be_invalid(lhs, masked) or can_be_invalid(
                    rhs, masked
                ):
                    grown |= acc.name not in masked
                    masked.add(acc.name)
    return frozenset(masked)


@value
class EmptyMean:
    """A reduction over a tensor axis that a launch can see empty: a mean's count, or a maximum or minimum, which raise
    over a row with no valid lane. `op` names it, a count by the mean it serves, `reduced` holds the tensor dims that
    the reduced lanes read, one per tile load feeding them, and `rows` the dims of the other axes, which give the
    logical rows."""

    span: Span
    op: Reduction | Serves
    reduced: tuple[Dim, ...]
    rows: tuple[Dim, ...]


def empty_mean_extents(kernel: Kernel) -> tuple[EmptyMean, ...]:
    """The reductions whose reduced lanes a tensor dim can empty. Elementwise operations intersect the valid intervals
    of their operands, so one feeding load over an empty axis leaves the reduced lanes with no valid lane."""
    assigned = [statement for statement in walk(kernel.body) if isinstance(statement, TileAssign)]
    tiles = {statement.var.name: statement.value for statement in assigned}
    found = [_empty_mean(mean, tiles) for mean in _checked_reduces(kernel.body)]
    return tuple(each for each in found if each is not None)


def _empty_mean(mean: Reduce, tiles: Mapping[str, Expr]) -> EmptyMean | None:
    feeds = list(_feeds(mean.operand, mean.axis, tiles, frozenset()))
    if not feeds:
        return None
    reduced: dict[Dim, None] = {}
    rows: dict[Dim, None] = {}
    for load, axis in feeds:
        kept = [index for index, sl in enumerate(load.slices) if not sl.squeeze]
        reduced[Dim(PY_INT, load.tensor, kept[axis], span=mean.span)] = None
        for index in kept[:axis] + kept[axis + 1 :]:
            rows[Dim(PY_INT, load.tensor, index, span=mean.span)] = None
    return EmptyMean(span=mean.span, op=_named(mean), reduced=tuple(reduced), rows=tuple(rows))


def _named(reduce: Reduce) -> Reduction | Serves:
    return reduce.op if reduce.serves is None else reduce.serves


def _checked_reduces(body: tuple[Stmt, ...]) -> Iterator[Reduce]:
    """Every reduction of `body` that raises over a row with no valid lane: a count, which a mean divides by, and a
    maximum or minimum. A raise's condition repeats the count of a check, so only its values are read."""
    for statement in walk(body):
        for root in statement.values if isinstance(statement, Raise) else children(statement):
            yield from _reduces(root)


def _reduces(e: Expr) -> Iterator[Reduce]:
    if isinstance(e, Reduce) and e.op in (Reduction.COUNT, Reduction.MAX, Reduction.MIN):
        yield e
    for child in children(e):
        yield from _reduces(child)


def _feeds(e: Expr, axis: int, tiles: Mapping[str, Expr], seen: frozenset[str]) -> Iterator[tuple[TileLoad, int]]:
    """The tile loads whose lanes reach the lanes of `e` along `axis`, each with the tile axis it reads there."""
    match e:
        case TileLoad():
            yield e, axis
        case Var(name=name) if name in tiles and name not in seen:
            yield from _feeds(tiles[name], axis, tiles, seen | {name})
        case Transpose(operand=inner):
            yield from _feeds(inner, 1 - axis, tiles, seen)
        case Local():
            yield from _feeds(inlined(e), axis, tiles, seen)
        case Unary() | Binary() | Math() | Select() | Cast() | Intrinsic() if is_elementwise(e):
            for child in children(e):
                yield from _feeds(child, axis, tiles, seen)
