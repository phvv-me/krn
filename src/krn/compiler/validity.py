import dataclasses
from collections.abc import Iterator, Mapping
from functools import cache

from .._internals import operation
from .._internals.dataclass import value
from ..errors import Span
from .dtypes import PY_INT
from .ir import (
    Binary,
    Blocked,
    Cast,
    Const,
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
    TileType,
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
        if isinstance(statement, (For, While, If, Try)):
            for region in bodies(statement):
                yield from walk(region)


def bodies(statement: Stmt) -> Iterator[tuple[Stmt, ...]]:
    """The directly nested statement sequences, in source order."""
    match statement:
        case For(body=inner) | While(body=inner):
            yield inner
        case If(then=then, orelse=orelse):
            yield then
            yield orelse
        case Try(body=body, handlers=handlers, orelse=orelse, final=final):
            yield body
            yield from (handler.body for handler in handlers)
            yield orelse
            yield final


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
    """Whether `e` can have an invalid lane, given the tile variables known to."""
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
            return False
        case FromFragment():
            return False
        case Local():
            return can_be_invalid(inlined(e), masked)
    return any(can_be_invalid(child, masked) for child in children(e))


def opens_at_zero(e: Expr, axis: int, opening: Mapping[str, frozenset[int]]) -> bool:
    """Whether each valid row of the tile `e` along `axis` holds its first element unless a tensor axis under it is
    empty: every load feeding those lanes reads the axis from index 0 to the tensor's end, and every other tile operand
    is valid everywhere or one lane along it. A row of `e` is then empty only where `check_empty_means` refuses the
    launch on the host, so a reduction over it raises nothing on the device. `opening` holds the axes along which each
    tile variable opens at zero."""
    match e:
        case TileLoad(slices=slices):
            window = [each for each in slices if not each.squeeze][axis]
            opens = window.stop is None and isinstance(window.start, Const) and window.start.value == 0
            return window.inside or opens
        case Var(name=name):
            return axis in opening.get(name, frozenset())
        case Reduce(axis=reduced, keepdims=True):
            return reduced == axis
        case Blocked(template="mean") | Pad() | FromFragment():
            return True
        case Transpose(operand=inner):
            return opens_at_zero(inner, 1 - axis, opening)
        case Local():
            return opens_at_zero(inlined(e), axis, opening)
        case Unary() | Binary() | Math() | Select() | Cast() | Intrinsic() if is_elementwise(e):
            return all(opens_at_zero(each, axis, opening) for each in children(e) if isinstance(each.type, TileType))
    return False


@value
class EmptyMean:
    """A reduction over a tensor axis that a launch can see empty: a mean's count, or a maximum or minimum, which raise
    over a row with no valid lane."""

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
    feeds = list(_feeds(mean.operand, mean.axis, tiles))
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


def _feeds(e: Expr, axis: int, tiles: Mapping[str, Expr]) -> Iterator[tuple[TileLoad, int]]:
    """The tile loads whose lanes reach the lanes of `e` along `axis`.

    Each comes once, with the tile axis that it reads there."""
    pending: list[tuple[Expr, int]] = [(e, axis)]
    seen: dict[tuple[int, int], Expr] = {}
    while pending:
        node, along = pending.pop()
        if (id(node), along) in seen:
            continue
        seen[id(node), along] = node
        match node:
            case TileLoad():
                yield node, along
            case Var(name=name) if name in tiles:
                pending.append((tiles[name], along))
            case Transpose(operand=inner):
                pending.append((inner, 1 - along))
            case Local():
                pending.append((inlined(node), along))
            case Unary() | Binary() | Math() | Select() | Cast() | Intrinsic() if is_elementwise(node):
                pending += [(child, along) for child in reversed([*children(node)])]
