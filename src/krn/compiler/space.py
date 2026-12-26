import dataclasses
from collections import Counter, defaultdict
from collections.abc import Collection, Iterator, Mapping, Sequence
from fractions import Fraction
from functools import partial
from typing import TYPE_CHECKING

import numpy as np

from .._internals.arithmetic import ceildiv
from ..frontend.geometry import Blocks, Items, Tiles
from ..frontend.memory import Space
from ..frontend.tensor import Tensor
from ..types.numbers.scalar import Scalar
from .constants import PHYSICAL
from .dtypes import I64, PY_INT
from .ir import (
    Assign,
    Atomic,
    Axis,
    Binary,
    Cast,
    Const,
    Dim,
    Expr,
    For,
    If,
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
    TileType,
    Unary,
    Var,
    While,
)
from .operators import BINARY, UNARY
from .signature import collective
from .validity import EmptyMean, bodies, children, walk

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

    from ..frontend.kernel import Kernel as Source

ITEM_GRID = "items().grid"
SHORT_LINE = 8

type Branches = tuple[tuple[Expr, bool], ...]

type Number = np.generic | Scalar | int | float | complex | Fraction
type Operand = Tensor | np.ndarray | Number | Mapping[str, Operand] | DataclassInstance | Source | partial | str | None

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
    """An `items` loop indexes a tensor shorter than the loop covers, so an access would run past its end."""

    def __init__(self, kernel: Kernel, count: Expr, covered: int, short: Sequence[tuple[Expr, int]]) -> None:
        mismatch = ", ".join(f"{spelled(each)} is {length}" for each, length in short)
        super().__init__(
            f"{kernel.name}: the `items` loop covers {covered} items from {spelled(count)}, but these tensors it "
            f"indexes are shorter: {mismatch}; each must hold every item, so the shapes do not fit"
        )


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
        case Select(cond=cond, then=first, orelse=second):
            return f"({spelled(first)} if {spelled(cond)} else {spelled(second)})"
        case Cast(operand=inner):
            return spelled(inner)
        case Binary(op=op, lhs=left, rhs=right):
            return f"({spelled(left)} {op.value} {spelled(right)})"
    return str(value)


def iteration_space(
    body: tuple[Stmt, ...],
    loops: Sequence[tuple[Expr, Var, tuple[tuple[Var, Expr], ...], tuple[Expr, ...], int, bool]],
    parameters: Collection[str],
    shapes: Mapping[str, tuple[Expr, ...]],
) -> tuple[Axis, ...]:
    """The axes of a captured body: one strided axis for each `items` loop, as long as its count and the parameter
    tensors its variable indexes whole, one tile axis for each grid axis and tile size that slices a tensor."""
    definitions = single_assignments(body)
    indexed: defaultdict[str, dict[Expr, None]] = defaultdict(dict)
    if loops:
        owners = {var: (var, *(coordinate for coordinate, _ in components)) for _, var, components, *_ in loops}
        limits = {
            index: closed(limit, definitions)
            for count, item, components, *_ in loops
            for index, limit in ((item, count), *components)
        }
        for index, dim, branches in item_indexes(body, parameters, owners):
            if index not in limits:
                continue
            required: Expr = dim
            limit = limits[index]
            if dim != limit:
                for cond, truth in reversed(branches):
                    first, second = (required, limit) if truth else (limit, required)
                    required = Select(PY_INT, cond, first, second, span=dim.span)
            indexed[index.name][required] = None
    items = dict.fromkeys(
        Axis(
            "x",
            1,
            tuple(dict.fromkeys((closed(count, definitions), *indexed[var.name]))),
            strided=True,
            counts=tuple(closed(each, definitions) for each in counts),
            run=run,
            apart=apart,
            component_extents=tuple(
                (closed(limit, definitions), *other)
                for coordinate, limit in components
                if (other := tuple(dim for dim in indexed[coordinate.name] if dim != limit))
            ),
        )
        for count, var, components, counts, run, apart in loops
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
    return "grid.sync" in _intrinsics(body)


def _intrinsics(body: tuple[Stmt, ...]) -> set[str]:
    """The names of the intrinsics that a body reads or calls."""
    found = (each for statement in walk(body) for expression in expressions(statement) for each in nested(expression))
    return {each.name for each in found if isinstance(each, Intrinsic)}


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


def reads_apart(body: tuple[Stmt, ...], index: Var, names: Sequence[Var], parameters: Collection[str]) -> bool:
    """Whether each item of a loop reads lines of its own, so the next items share none of them.

    It does where it walks a line, or where the loop crosses a tensor's rows: its last name, or `index` where it has
    none, indexes an axis before the tensor's last."""
    last = names[-1] if names else index
    owners = {index: (index, *names)}
    return _walks_a_line(body) or any(
        found == last and dim.axis + 1 < dim.tensor.type.rank
        for found, dim, _ in item_indexes(body, parameters, owners, owners[index])
    )


def _walks_a_line(body: tuple[Stmt, ...]) -> bool:
    """Whether a pass of the body walks more than `SHORT_LINE` elements, in a loop or along a tile.

    A loop whose trips only the launch knows counts as long."""
    return any(
        isinstance(statement, While)
        or (isinstance(statement, For) and not _is_short(statement))
        or any(
            isinstance(found.type, TileType) and max(found.type.shape, default=1) > SHORT_LINE
            for expression in expressions(statement)
            for found in nested(expression)
        )
        for statement in walk(body)
    )


def _is_short(loop: For) -> bool:
    """Whether the loop runs `SHORT_LINE` trips at most, by its constant bounds."""
    match loop.lo, loop.hi:
        case Const(value=int(first)), Const(value=int(last)):
            return ceildiv(last - first, loop.step) <= SHORT_LINE
    return False


def loops(kernel: Kernel) -> bool:
    """Whether an item of the kernel runs a loop of its own, so it walks many elements.

    The run of an `items` loop is itself a `while` of the body, so what counts is a `for`, or a `while` inside
    another."""
    own = list(walk(kernel.body))
    return any(isinstance(statement, For) for statement in own) or any(
        isinstance(inner, While) for outer in own if isinstance(outer, While) for inner in walk(outer.body)
    )


def _row_grid(rows: int, columns: int, threads: int, run: int) -> Blocks | None:
    """Give each row a grid axis when it fills at least one block."""
    covered = threads * run
    return Blocks(ceildiv(columns, covered), max(1, rows), threads=threads) if columns >= covered else None


def _is_placed(kernel: Kernel) -> bool:
    """Whether a kernel reads the number of its thread, lane or block, so that a launch decides its work."""
    return any(name.startswith(PHYSICAL) for name in _intrinsics(kernel.body))


def runs_once(kernel: Kernel) -> bool:
    """Whether one thread runs a kernel from top to end: a plain program with loops, none over `items`."""
    loops = any(isinstance(each, For | While) for each in walk(kernel.body))
    return loops and not kernel.space and kernel.single_block is None and not _is_placed(kernel)


def geometry(kernel: Kernel, values: Sequence[Operand], threads: int) -> Items | Blocks:
    """The launch the body of `kernel` asks for, from `values`, the arguments in parameter order."""
    if not kernel.space:
        if kernel.single_block is not None or next(tile_uses(kernel.body), None) is not None:
            return Blocks(1)
        if _is_placed(kernel):
            raise LaunchError(kernel, "its body has no `items(n)` loop and slices no tensor with `block.tile`")
        return Blocks(1, threads=1)
    strided = [axis for axis in kernel.space if axis.strided]
    tiled = [axis for axis in kernel.space if not axis.strided]
    if strided and tiled:
        raise LaunchError(kernel, "its body mixes `items(n)` loops with `block.tile` slices")
    arguments = dict(zip((name for name, _ in kernel.params), values, strict=True))
    if strided:
        count = max(1, *(extent(kernel, axis, arguments) for axis in strided))
        if len(strided) == 1 and strided[0].counts:
            rows, cols = (evaluate(each, arguments) for each in strided[0].counts)
            if grid := _row_grid(rows, cols, threads, strided[0].run):
                return grid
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
    the blocks along it would tile the same elements and write the same output."""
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
        if axis.strided:
            return item_extent(kernel, axis, arguments)
        readings = [evaluate(each, arguments) for each in axis.extents]
    except Unreadable as unreadable:
        raise LaunchError(kernel, f"its extent reads {unreadable}, which the host cannot evaluate") from None
    if len(set(readings)) > 1:
        lengths = sorted(set(readings))
        raise LaunchError(kernel, f"the tensors it tiles along grid axis {axis.grid} have lengths {lengths}")
    return readings[0]


def item_extent(kernel: Kernel, axis: Axis, arguments: Mapping[str, Operand]) -> int:
    """Check the linear extent of the loop and each coordinate that directly indexes an operand."""
    covered = evaluate(axis.extents[0], arguments)
    groups = (axis.extents, *axis.component_extents) if covered > 0 else (axis.extents,)
    for count, *dimensions in groups:
        if not dimensions:
            continue
        size = covered if count == axis.extents[0] else evaluate(count, arguments)
        limits = [(dim, evaluate(dim, arguments)) for dim in dimensions]
        mismatched = [(dim, length) for dim, length in limits if length < size]
        if mismatched:
            raise ShapeError(kernel, count, size, mismatched)
    return covered


def check_item_extents(kernel: Kernel, arguments: Mapping[str, Operand]) -> None:
    """Validate host-readable item bounds even when the launch dimensions are already known."""
    for axis in kernel.space:
        if axis.strided and (len(axis.extents) > 1 or axis.component_extents):
            try:
                item_extent(kernel, axis, arguments)
            except Unreadable:
                continue


def check_empty_means(kernel: Kernel, means: Sequence[EmptyMean], values: Sequence[Operand]) -> None:
    """Raise ZeroDivisionError before launch for a reduction whose reduced axis is empty on these arguments, naming its
    operation (count for a mean's denominator)."""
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
    raise TypeError(
        f"expected a krn tensor or a NumPy array, got {type(value).__name__}: a launch does not adopt another "
        "library's array yet; view it once with krn.asarray(x, dtype=...), which shares its memory, and pass the view"
    )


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


def item_indexes(
    body: tuple[Stmt, ...],
    parameters: Collection[str],
    owners: Mapping[Var, tuple[Var, ...]],
    items: tuple[Var, ...] = (),
    bounded: frozenset[tuple[Var, Dim]] = frozenset(),
    branches: Branches = (),
) -> Iterator[tuple[Var, Dim, Branches]]:
    """Parameter dimensions indexed by a bare variable. A branch proving its loop item fits a dimension can
    access that dimension without imposing a minimum length on the whole launch."""
    for statement in body:
        accesses: list[Store | Load | Atomic] = [statement] if isinstance(statement, Store) else []
        for expression in expressions(statement):
            accesses.extend(found for found in nested(expression) if isinstance(found, Load | Atomic))
        for access in accesses:
            tensor = access.tensor
            if tensor.space is Space.GLOBAL and tensor.path[0] in parameters:
                for axis, index in enumerate(access.index):
                    if isinstance(index, Var):
                        dim = Dim(PY_INT, tensor, axis, span=access.span)
                        if (index, dim) not in bounded:
                            yield index, dim, branches
        if isinstance(statement, If):
            host_known = _shape_test(statement.cond, parameters)
            for branch, truth in ((statement.then, True), (statement.orelse, False)):
                limits = ((item, dim) for item in items for dim in _item_limits(statement.cond, item, truth))
                active = (*branches, (statement.cond, truth)) if host_known else branches
                yield from item_indexes(branch, parameters, owners, items, bounded.union(limits), active)
        elif isinstance(statement, While) and statement.items is not None:
            yield from item_indexes(
                statement.body, parameters, owners, owners.get(statement.items, ()), branches=branches
            )
        else:
            for region in bodies(statement):
                yield from item_indexes(region, parameters, owners, items, bounded, branches)


def _shape_test(test: Expr, parameters: Collection[str]) -> bool:
    """Whether a branch compares integer literals and immutable argument dimensions readable before launch."""
    if not isinstance(test, Binary) or test.op not in (Op.LT, Op.LE, Op.EQ, Op.NE, Op.GE, Op.GT):
        return False
    for side in (test.lhs, test.rhs):
        if isinstance(side, Cast) and side.type == I64:
            side = side.operand
        if isinstance(side, Dim) and side.tensor.path[0] in parameters:
            continue
        if not isinstance(side, Const) or not isinstance(side.value, int):
            return False
    return True


def _item_limits(test: Expr, item: Var, truth: bool) -> Iterator[Dim]:
    """Dimensions strictly above the item on this branch. The signed 64-bit coercion of a shape is exact."""
    if isinstance(test, Unary) and test.op is Op.NOT:
        yield from _item_limits(test.operand, item, not truth)
    if isinstance(test, Binary):
        if test.op is (Op.LAND if truth else Op.LOR):
            yield from _item_limits(test.lhs, item, truth)
            yield from _item_limits(test.rhs, item, truth)
        if test.op is (Op.LT if truth else Op.GE) and test.lhs == item:
            extent = test.rhs
        elif test.op is (Op.GT if truth else Op.LE) and test.rhs == item:
            extent = test.lhs
        else:
            return
        if isinstance(extent, Cast) and extent.type == I64:
            extent = extent.operand
        if isinstance(extent, Dim):
            yield extent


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
    return children(statement)


def reads(kernel: Kernel) -> frozenset[tuple[str, ...]]:
    """The paths of the tensors the kernel loads from, as `kernel.written` names the ones it stores to."""
    return frozenset(
        found.tensor.path
        for statement in walk(kernel.body)
        for expression in expressions(statement)
        for found in nested(expression)
        if isinstance(found, Load | TileLoad | Atomic)
    )


def nested(expression: Expr) -> Iterator[Expr]:
    """The expression and every expression inside it, a shared one once."""
    pending, seen = [expression], set[int]()
    while pending:
        if id(each := pending.pop()) not in seen:
            seen.add(id(each))
            yield each
            pending += reversed([*children(each)])
