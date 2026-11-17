"""What the body of a kernel says about its launch: the iteration space and the cooperative barrier.

Capture records the `items(n)` loops and their variables. The block tiles are found here, in the slices that load and
store tensors: a slice that starts at `block.index.<axis> * size` makes grid axis `axis` cover `size` elements of the
dimension it slices. A launcher evaluates the extents on the arguments and gets a geometry, so `k(a, b, c)` needs no
geometry in brackets. A body that says nothing needs `launch=`.
"""

import dataclasses
import operator
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np

from krn import Tensor
from krn._internals.arithmetic import ceildiv
from krn.frontend.geometry import Blocks, Items, Tiles
from krn.frontend.memory import Space
from krn.types.numbers.scalar import Scalar

from ..errors import Span
from .dtypes import PY_INT
from .ir import (
    Assign,
    Axis,
    Binary,
    Cast,
    Const,
    Dim,
    Expr,
    Intrinsic,
    Kernel,
    Load,
    Op,
    Param,
    Select,
    SliceExpr,
    Stmt,
    Store,
    Sync,
    TensorRef,
    TileLoad,
    TileStore,
    Unary,
    Var,
)
from .signature import collective
from .validity import EmptyMean, children, walk

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

ITEM_GRID = "items().grid"  # the prefix of the locals of an `items(n, m)` loop that reads its pair from the grid

type Number = np.generic | Scalar | int | float | complex
type Operand = Tensor | np.ndarray | Number | Mapping[str, Operand] | DataclassInstance

BINARY: dict[Op, Callable[[int, int], int | bool]] = {
    Op.ADD: operator.add,
    Op.SUB: operator.sub,
    Op.MUL: operator.mul,
    Op.DIV: operator.floordiv,
    Op.MOD: operator.mod,
    Op.AND: operator.and_,
    Op.OR: operator.or_,
    Op.XOR: operator.xor,
    Op.SHL: operator.lshift,
    Op.SHR: operator.rshift,
    Op.LT: operator.lt,
    Op.LE: operator.le,
    Op.GT: operator.gt,
    Op.GE: operator.ge,
    Op.EQ: operator.eq,
    Op.NE: operator.ne,
    Op.LAND: lambda a, b: a and b,
    Op.LOR: lambda a, b: a or b,
}
UNARY: dict[Op, Callable[[int], int | bool]] = {
    Op.NEG: operator.neg,
    Op.NOT: operator.not_,
    Op.INVERT: operator.invert,
}
FIXES = (
    "write the loop as `for i in items(n)`, or slice the tensors with `block.tile`, so the body says how big the work "
    "is; or pass `launch=Items(n)` or `launch=Blocks(...)` to the call"
)


class LaunchError(ValueError):
    """The launch geometry of a kernel cannot be read from its body and its arguments."""

    def __init__(self, kernel: Kernel, reason: str) -> None:
        super().__init__(f"{kernel.name}: the launch geometry cannot be inferred, {reason}; {FIXES}")


class SingleBlockError(ValueError):
    """A whole-tensor reduction of a kernel runs in one block, and this launch has more: each block would fold every
    element again and write its own partial result."""

    def __init__(self, kernel: Kernel, blocks: int) -> None:
        reduction = kernel.single_block.reduction if kernel.single_block is not None else "reduce"
        super().__init__(
            f"{kernel.name}: `{reduction}()` over a whole tensor is folded in one block, and this launch has {blocks} "
            "blocks, so each block would write its own partial result; launch `Blocks(1, threads=...)` for it, or "
            "reduce the tensor on the host"
        )


class ShapeError(ValueError):
    """An `items` loop indexes a tensor shorter than the loop covers, so an access would run past its end; an exact
    loop (a whole-array return) also refuses a tensor longer than it covers, as NumPy does."""

    def __init__(
        self, kernel: Kernel, count: Expr, covered: int, short: Sequence[tuple[Expr, int]], *, exact: bool = False
    ) -> None:
        mismatch = ", ".join(f"{spelled(each)} is {length}" for each, length in short)
        if exact:
            reason = (
                f"these tensors it reads have other lengths: {mismatch}; a whole-array expression takes operands of "
                "the same length"
            )
        else:
            reason = (
                f"these tensors it indexes are shorter: {mismatch}; each must hold every item, so the shapes do not fit"
            )
        super().__init__(f"{kernel.name}: the `items` loop covers {covered} items from {spelled(count)}, but {reason}")


class Unreadable(Exception):
    """An extent reads something only the device has: a local variable, a tensor element, an intrinsic."""


def spelled(value: Expr) -> str:
    """An extent as the body spells it, for a message: `x.shape[0]`, a parameter, a constant or their arithmetic."""
    match value:
        case Dim(tensor=tensor, axis=dimension):
            return f"{'.'.join(tensor.path)}.shape[{dimension}]"
        case Param(path=path):
            return ".".join(path)
        case Const(value=constant):
            return str(constant)
        case Cast(operand=inner):
            return spelled(inner)
        case Binary(op=op, lhs=left, rhs=right):
            return f"({spelled(left)} {op.value} {spelled(right)})"
    return str(value)


def iteration_space(
    body: tuple[Stmt, ...],
    loops: Sequence[tuple[Expr, Var, tuple[Expr, ...], int]],
    parameters: Collection[str],
    shapes: Mapping[str, tuple[Expr, ...]],
    exact: Collection[str] = (),
) -> tuple[Axis, ...]:
    """The axes of a captured body: one strided axis for each `items` loop, as long as its count and the parameter
    tensors its variable indexes whole, one tile axis for each grid axis and tile size that slices a tensor. A tile
    axis is as long as the tensors the body stores with it, else loads. A returned array's extent is its shape, which
    the host plans from the inputs, so `shapes` gives it by name. The loops whose variable is in `exact` are whole-array
    returns, which take tensors of exactly their count. A loop is its count, its variable, the two counts of a loop
    that reads its pair from the grid (empty for any other loop) and the run of second indices its threads walk."""
    definitions = single_assignments(body)
    indexed = item_indexes(body, parameters)
    items = dict.fromkeys(
        Axis(
            "x",
            1,
            tuple(dict.fromkeys((closed(count, definitions), *indexed[var.name]))),
            strided=True,
            exact=var.name in exact,
            counts=tuple(closed(each, definitions) for each in counts),
            run=run,
        )
        for count, var, counts, run in loops
    )
    stored: defaultdict[tuple[str, int], dict[Expr, None]] = defaultdict(dict)
    loaded: defaultdict[tuple[str, int], dict[Expr, None]] = defaultdict(dict)
    for tensor, slices, writes in tile_uses(body):
        for dimension, tile in enumerate(slices):
            if (grid := block_axis(tile)) is not None:
                if tensor.path[0] in shapes:
                    extent = shapes[tensor.path[0]][dimension]
                else:
                    extent = Dim(PY_INT, tensor, dimension, span=tile.span)
                (stored if writes else loaded)[grid, tile.extent][extent] = None
    tiles = (Axis(*key, tuple(stored.get(key) or loaded[key])) for key in dict.fromkeys((*stored, *loaded)))
    return (*items, *tiles)


def synchronizes(body: tuple[Stmt, ...]) -> bool:
    """Whether the body calls `grid.sync()`, which needs a cooperative launch."""
    return any(
        isinstance(found, Intrinsic) and found.name == "grid.sync"
        for statement in walk(body)
        for expression in expressions(statement)
        for found in nested(expression)
    )


def joins(body: tuple[Stmt, ...]) -> bool:
    """Whether the body joins a barrier or a collective, which every lane of its group must reach. A block's barrier is
    a `Sync` statement, which holds no expression, so the statements are checked as well as their expressions."""
    return any(
        isinstance(statement, Sync) or any(joins_value(expression) for expression in expressions(statement))
        for statement in walk(body)
    )


def joins_value(expression: Expr) -> bool:
    """Whether the expression, or one inside it, is a barrier or a collective."""
    return any(isinstance(found, Intrinsic) and collective(found.name) for found in nested(expression))


def geometry(kernel: Kernel, values: Sequence[Operand], threads: int) -> Items | Blocks:
    """The launch the body of `kernel` asks for, from `values`, the arguments in parameter order.

    A grid-stride `items` loop is covered by `Items`, as long as the longest loop. A kernel whose one loop reads its
    pair from the grid (`Axis.counts`) takes that grid instead: one row of blocks for each first index, and blocks of
    `threads` threads along x that cover the second, each thread walking the axis's `run` consecutive second
    indices, which is the launch its threads recognize. A second count below one block of runs keeps `Items`, since a
    grid row would be mostly idle threads. Tiles give one block
    for each tile along the grid axis they follow, rounded up. A body that reduces a whole tensor and has no loop is
    one block. A launch always has one block at least.
    """
    strided = [axis for axis in kernel.space if axis.strided]
    tiled = [axis for axis in kernel.space if not axis.strided]
    if not kernel.space and kernel.single_block is not None:
        return Blocks(1)
    if not kernel.space:
        raise LaunchError(kernel, "its body has no `items(n)` loop and slices no tensor with `block.tile`")
    if strided and tiled:
        raise LaunchError(kernel, "its body mixes `items(n)` loops with `block.tile` slices")
    arguments = dict(zip((name for name, _ in kernel.params), values, strict=True))
    if strided:
        count = max(1, *(extent(kernel, axis, arguments) for axis in strided))
        if len(strided) == 1 and strided[0].counts:
            rows, cols = (evaluate(each, arguments) for each in strided[0].counts)
            covered = threads * strided[0].run  # the second indices one block covers
            if cols >= covered:
                return Blocks(ceildiv(cols, covered), max(1, rows), threads=threads)
        return Items(count)
    blocks: dict[str, int] = {}
    for axis in tiled:
        if axis.grid in blocks:
            raise LaunchError(kernel, f"its body tiles grid axis {axis.grid} by more than one size")
        blocks[axis.grid] = max(1, ceildiv(extent(kernel, axis, arguments), axis.tile))
    return Blocks(blocks.get("x", 1), blocks.get("y", 1), blocks.get("z", 1))


class UnusedAxisError(ValueError):
    """An explicit launch with more than one block along a grid axis the kernel never reads."""

    def __init__(self, kernel: Kernel, axis: str, count: int) -> None:
        super().__init__(
            f"{kernel.name}: the kernel does not use grid axis {axis}, but the launch has {count} blocks along it: "
            "every block repeats the same work and writes the same output, so the result is silently wrong; tile that "
            "axis "
            "with `block.tile` (for a matrix, `rows, cols = block.tile(bm, bn)`, rows along y and columns along x), or "
            f"launch one block along {axis}"
        )


def refuse_unused_axes(kernel: Kernel, launch: Items | Blocks | Tiles) -> None:
    """Refuse a tiled kernel launched with more than one block along a grid axis its tiles and coordinates never read:
    the blocks along it would tile the same elements and write the same output. A kernel that tiles no axis has no
    tiling to mismatch, so its blocks run the same thread-indexed body and store the same values; an atomic accumulated
    across such blocks is not refused here."""
    if isinstance(launch, Items) or not kernel.space:
        return
    blocks = launch.blocks if isinstance(launch, Tiles) else launch
    read = block_axes_read(kernel)
    for axis, count in (("x", blocks.x), ("y", blocks.y), ("z", blocks.z)):
        if count > 1 and axis not in read:
            raise UnusedAxisError(kernel, axis, count)


def block_axes_read(kernel: Kernel) -> set[str]:
    """The grid axes the body reads: those of its block tiles, and each `block.index` coordinate an expression reads.
    The coordinates an `items` loop reads for its own pair (`ITEM_GRID`) are not reads of the body."""
    read = {axis.grid for axis in kernel.space}
    for statement in walk(kernel.body):
        if isinstance(statement, Assign) and statement.var.name.startswith(ITEM_GRID):
            continue
        for expression in expressions(statement):
            for found in nested(expression):
                if isinstance(found, Intrinsic) and found.name.startswith("block.index."):
                    read.add(found.name.removeprefix("block.index."))
    return read


def extent(kernel: Kernel, axis: Axis, arguments: Mapping[str, Operand]) -> int:
    """How long `axis` is on these arguments. A tile's tensors must agree. An `items` loop covers its count, the first
    extent, and each tensor it indexes must be at least that long, so an access stays in bounds."""
    try:
        readings = [evaluate(each, arguments) for each in axis.extents]
    except Unreadable as unreadable:
        raise LaunchError(kernel, f"its extent reads {unreadable}, which the host cannot evaluate") from None
    if axis.strided:
        covered, *lengths = readings
        pairs = list(zip(axis.extents[1:], lengths, strict=True))
        if axis.exact and (mismatched := [(each, length) for each, length in pairs if length != covered]):
            raise ShapeError(kernel, axis.extents[0], covered, mismatched, exact=True)
        short = [(each, length) for each, length in pairs if length < covered]
        if short:
            raise ShapeError(kernel, axis.extents[0], covered, short)
        return covered
    if len(set(readings)) > 1:
        lengths = sorted(set(readings))
        raise LaunchError(kernel, f"the tensors it tiles along grid axis {axis.grid} have lengths {lengths}")
    return readings[0]


def check_empty_means(kernel: Kernel, means: Sequence[EmptyMean], values: Sequence[Operand]) -> None:
    """Raise ZeroDivisionError before launch for a reduction whose reduced axis is empty on these arguments, naming its
    operation (count for a mean's denominator). With no logical row there is nothing to evaluate, so it raises only when
    every row dimension is at least 1."""
    arguments = dict(zip((name for name, _ in kernel.params), values, strict=True))
    for mean in means:
        dims = [dim for dim in mean.reduced if evaluate(dim, arguments) == 0]
        if dims and all(evaluate(dim, arguments) >= 1 for dim in mean.rows):
            dim = dims[0]
            tensor = ".".join(dim.tensor.path)
            raise ZeroDivisionError(f"{mean.span}: {mean.op} over an empty axis: {tensor}.shape[{dim.axis}] is 0")


def evaluate(expression: Expr, arguments: Mapping[str, Operand]) -> int:
    """An extent on the arguments: constants, scalar parameters, tensor dimensions and integer arithmetic."""
    match expression:
        case Const(value=value):
            return int(value)
        case Param(path=path):
            return whole(operand(arguments, path))
        case Dim(tensor=tensor, axis=axis):
            return length(operand(arguments, tensor.path), axis)
        case Cast(operand=inner):
            return evaluate(inner, arguments)
        case Unary(op=op, operand=inner) if op in UNARY:
            return int(UNARY[op](evaluate(inner, arguments)))
        case Binary(op=op, lhs=lhs, rhs=rhs) if op in BINARY:
            return int(BINARY[op](evaluate(lhs, arguments), evaluate(rhs, arguments)))
        case Select(cond=cond, then=then, orelse=orelse):
            return evaluate(then if evaluate(cond, arguments) else orelse, arguments)
        case Var(name=name):
            raise Unreadable(f"the local variable `{name}`")
    raise Unreadable(f"a {type(expression).__name__}")


def operand(arguments: Mapping[str, Operand], path: tuple[str, ...]) -> Operand:
    """The argument at `path`: a parameter, then the fields of a struct, whether it is a mapping or an object."""
    value = arguments[path[0]]
    for name in path[1:]:
        value = value[name] if isinstance(value, Mapping) else getattr(value, name)
    return value


def whole(value: Operand) -> int:
    if isinstance(value, Scalar):
        return int(value.value)
    if isinstance(value, int | float | np.integer | np.floating | np.bool_):
        return int(value)
    raise Unreadable(f"a {type(value).__name__} scalar")


def length(value: Operand, axis: int) -> int:
    match value:
        case Tensor() | np.ndarray():
            return value.shape[axis]
    raise TypeError(f"expected a tensor, got {type(value).__name__}")


def block_axis(tile: SliceExpr) -> str | None:
    """The grid axis a slice follows when it is the tile of a block, `[block.index.<axis> * size, + size)`."""
    match tile.start:
        case Binary(
            op=Op.MUL,
            lhs=Cast(operand=Intrinsic(name=name)) | Intrinsic(name=name),
            rhs=Const(value=size),
        ):
            follows = size == tile.extent
        case Cast(operand=Intrinsic(name=name)) | Intrinsic(name=name):
            follows = tile.extent == 1
        case _:
            return None
    return name.removeprefix("block.index.") if follows and name.startswith("block.index.") else None


def tile_uses(body: tuple[Stmt, ...]) -> Iterator[tuple[TensorRef, tuple[SliceExpr, ...], bool]]:
    """Every tile of a global tensor the body loads or stores: the tensor, its slices and whether it is written."""
    for statement in walk(body):
        if isinstance(statement, TileStore) and statement.tensor.space is Space.GLOBAL:
            yield statement.tensor, statement.slices, True
        for expression in expressions(statement):
            for found in nested(expression):
                if isinstance(found, TileLoad) and found.tensor.space is Space.GLOBAL:
                    yield found.tensor, found.slices, False


def item_indexes(body: tuple[Stmt, ...], parameters: Collection[str]) -> defaultdict[str, dict[Dim, None]]:
    """The dimensions of the parameter tensors each item variable indexes whole: `x[i]` covers the length of `x` along
    axis 0. A returned array is not a parameter, since the launch allocates it to fit its loop."""
    indexed: defaultdict[str, dict[Dim, None]] = defaultdict(dict)
    for tensor, index, span in element_uses(body):
        if tensor.space is Space.GLOBAL and tensor.path[0] in parameters:
            for dimension, element in enumerate(index):
                if isinstance(element, Var):
                    indexed[element.name][Dim(PY_INT, tensor, dimension, span=span)] = None
    return indexed


def element_uses(body: tuple[Stmt, ...]) -> Iterator[tuple[TensorRef, tuple[Expr, ...], Span]]:
    """Every scalar element the body stores or loads: the tensor, its index and the span of the access."""
    for statement in walk(body):
        if isinstance(statement, Store):
            yield statement.tensor, statement.index, statement.span
        for expression in expressions(statement):
            for found in nested(expression):
                if isinstance(found, Load):
                    yield found.tensor, found.index, found.span


def single_assignments(body: tuple[Stmt, ...]) -> dict[str, Expr]:
    """The locals the body assigns once, at its top level: what they stand for in any expression that reads them."""
    assigned = Counter(statement.var.name for statement in walk(body) if isinstance(statement, Assign))
    return {
        statement.var.name: statement.value
        for statement in body
        if isinstance(statement, Assign) and assigned[statement.var.name] == 1
    }


def closed(expression: Expr, definitions: Mapping[str, Expr]) -> Expr:
    """`expression` with the locals it reads replaced by what they stand for, as far as `definitions` says."""
    if isinstance(expression, Var):
        return closed(definitions[expression.name], definitions) if expression.name in definitions else expression
    match expression:
        case Binary(lhs=lhs, rhs=rhs):
            return dataclasses.replace(expression, lhs=closed(lhs, definitions), rhs=closed(rhs, definitions))
        case Unary(operand=inner) | Cast(operand=inner):
            return dataclasses.replace(expression, operand=closed(inner, definitions))
        case Select(cond=cond, then=then, orelse=orelse):
            return dataclasses.replace(
                expression,
                cond=closed(cond, definitions),
                then=closed(then, definitions),
                orelse=closed(orelse, definitions),
            )
    return expression


def expressions(statement: Stmt) -> Iterator[Expr]:
    """The expressions a statement holds directly, not those of the statements nested in it."""
    for field in dataclasses.fields(statement):
        value = getattr(statement, field.name)
        if isinstance(value, Expr):
            yield value
        elif isinstance(value, tuple):
            yield from (item for item in value if isinstance(item, Expr))


def nested(expression: Expr) -> Iterator[Expr]:
    """The expression and every expression inside it."""
    yield expression
    for child in children(expression):
        yield from nested(child)
