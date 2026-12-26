from collections.abc import Callable, Collection, Generator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from functools import partial, reduce
from math import gcd, prod

from ....compiler.contract import ReductionOrder
from ....compiler.dtypes import BF16, F16, F32, I32, I64, U1, Dtype, Kind
from ....compiler.ir import Facts
from ....compiler.ir import Op as Arith
from ....compiler.layout import SHARED_ALIGNMENT
from ....trees import Blocks, Chain, Halving, Pins, Strides, Tree
from ...arithmetic import ceildiv
from ...constants import LINE_BYTES, LOOP_KEPT
from ...dataclass import node
from .. import ops
from ..builder import Rewriter
from ..context import Context, Pass, Refusal
from ..ops import Axis, BarrierScope, CollectiveScope, CombineOp, IndexKind, Op
from ..regions import Decision, Kernel, Region, defs, uses, walk, without_unread
from ..size import MAX_REGISTERS, SizeClass
from ..types import INDEX, Level, PtrType, Space, TileLayout, TileType, Type, element, is_shared
from ..values import ConstValue, Provenance, Value
from ..verify import divergent_values
from .collectives import PINNED, Machine, accumulator, combine, identity, scan_rows
from .constants import ELEMENTWISE
from .owned import OwnedRows
from .row_reads import loaded_bytes

TREE_DTYPES = (F16, BF16, F32)
TABLE_ELEMENTS = 256
SERIAL_TABLE_ELEMENTS = 1 << 16
SPLIT_MARGIN = 1.25
STRIDE_MARGIN = 4
REPLICATED_ELEMENTS = 8
ELEMENT_SCOPE = (("scope", "element"),)
TREE_ROUNDS = 64
UNROLLED = 8
VECTOR_VALUES = 16
WALKED_BYTES = 128
WALKED_TOTALS = 16
WALKED_VALUES = 4
VECTOR_OPS = 4096
STAGE_RUN = 8
REGISTER_RUN = 4
TRIP_RUNS = 2
STAGED_BYTES = 1 << 14
BANK_BYTES = 4
RECOMPUTE_OPS = 64
ADDRESSABLE = (ops.TileReduce, ops.TileScan)
PRODUCERS = (
    *ELEMENTWISE,
    ops.TileLoad,
    ops.Fill,
    ops.Arange,
    ops.Transpose,
    ops.Flip,
    ops.Repeat,
    ops.Broadcast,
    ops.Pad,
    ops.Reshape,
    ops.Windows,
    ops.TileReduce,
    ops.TileScan,
)
FOLD = {
    Arith.ADD: lambda a, b: a + b,
    Arith.SUB: lambda a, b: a - b,
    Arith.MUL: lambda a, b: a * b,
    Arith.DIV: lambda a, b: a // b if b else None,
    Arith.MOD: lambda a, b: a % b if b else None,
}
REFUSED = (ops.Dot, ops.LocalGet, ops.LocalSet)


def _fold_name(op: ops.TileReduce) -> str:
    """The name `explain()` and a receipt give a reduction: what it combines, along what, of which tile."""
    along = f"axis {op.axes[0]}" if len(op.axes) == 1 else f"axes {list(op.axes)}"
    return f"{op.op} along {along} of {list(_tile(op.x).shape)}"


def halving[T](leaves: list[T], join: Callable[[T, T], T]) -> T:
    """The leaves joined in a balanced tree that pairs leaf i with leaf i + n/2 first, n the leaves rounded up to a
    power of two (a missing partner passes the leaf on): the order of the pinned xor butterfly of a warp that holds the
    leaves in its first lanes."""
    size = 1
    while size < len(leaves):
        size *= 2
    while size > 1:
        half = size // 2
        leaves = [join(leaves[i], leaves[i + half]) if i + half < len(leaves) else leaves[i] for i in range(half)]
        size = half
    return leaves[0]


class Access:
    """How a reader takes a tile it reads: at its own element (`IN_PLACE`); in a loop of its own that visits each
    element once (`FOLD`: a reduction); at the permuted coordinates of a transpose (`GATHER`, which keeps a stage); or
    at coordinates several elements share (`MANY`: a broadcast, a repeat)."""

    IN_PLACE, FOLD, GATHER, MANY = "in place", "fold", "gather", "many"


def _slots(op: ops.TileReduce, out: Sequence[Value]) -> list[Value | None]:
    """The coordinates of an element that `op` folds into its element `out`, None along a folded axis."""
    kept = iter(out)
    axes = range(len(_tile(op.x).shape))
    return [None if axis in op.axes else (out[axis] if op.keepdims else next(kept)) for axis in axes]


@node
class Distribution:
    """The elements one lane holds of a tile of `shape`: `registers` of them, the lane's `r`th at the row-major position
    `r * lanes + lane` (cyclic) or `lane * registers + r` (blocked), the axes taken slowest first in `order` where one
    is given (the lanes then run along its last axis). A cyclic tile with a `run` above 1 gives each lane `run`
    consecutive elements before the next lane's, `(r // run) * lanes * run + lane * run + r % run`, the order of a
    vector store's and a fold's runs, so a lane's registers fill and drain as vectors."""

    shape: tuple[int, ...]
    lanes: int
    layout: TileLayout
    local: bool = False
    order: tuple[int, ...] = ()
    run: int = 1

    @property
    def elements(self) -> int:
        return prod(self.shape)

    @property
    def registers(self) -> int:
        return -(-self.elements // self.lanes)

    @property
    def full(self) -> int:
        """The first registers, in each of which every lane holds an element."""
        if self.layout is TileLayout.BLOCKED and self.padded:
            return 0
        return self.elements // (self.lanes * self.run) * self.run

    @property
    def padded(self) -> bool:
        return self.registers * self.lanes != self.elements


@node
class Frame:
    """The loop being built: its `register`, and the `coords` of the element it holds under `dist`."""

    dist: Distribution
    register: Value
    coords: tuple[Value, ...]


@node
class Element:
    """One element of a tile as a scalar value, and the boolean that says its lane is valid (None: always)."""

    value: Value
    valid: Value | None = None


@node
class Registers:
    """A tile each thread keeps its own elements of: `values[register]`, and `valids` when a lane can be invalid."""

    values: Value
    valids: Value | None
    dist: Distribution


@node
class Table:
    """A tile every thread holds in full, row-major. Without `valids`, `bound` is the load whose bounds decide which of
    its lanes are invalid, tested where they are read."""

    values: Value
    valids: Value | None
    shape: tuple[int, ...]
    bound: ops.TileLoad | None = None


@node
class Shared:
    """A tile in block-shared memory, written under a barrier: row-major over its axes, or over `order`, each row of the
    last axis `pad` elements longer than the tile (so lanes that step along the other axes meet different banks).
    `bound` is as for a `Table`."""

    values: Value
    valids: Value | None
    shape: tuple[int, ...]
    order: tuple[int, ...] = ()
    pad: int = 0
    bound: ops.TileLoad | None = None


type Home = Registers | Table | Shared


@node
class Site:
    """An operation of the kernel, the region that holds it and its place in the order of the kernel."""

    op: Op
    region: int
    order: int


@node
class Reader:
    """An operation that reads `value`."""

    site: Site
    value: Value


@node
class Carry:
    """A tile a loop carries: it enters as `init`, the body reads it as `arg`, the body yields `yielded`, and `result`
    is its last value. All four share one home."""

    init: Value
    arg: Value
    yielded: Value
    result: Value

    @classmethod
    def of(cls, loop: ops.For) -> list[Carry]:
        """The tiles `loop` carries from one step to the next."""
        tiles = [(position, init) for position, init in enumerate(loop.inits) if _is_tile(init)]
        if not tiles:
            return []
        end = loop.body.ops[-1] if loop.body.ops else None
        if not isinstance(end, ops.Yield):
            raise Refusal("for", "a loop that carries a tile ends in a yield", loop.span)
        return [
            cls(init, loop.body.args[1 + position], end.values[position], loop.results[position])
            for position, init in tiles
        ]


@node
class Verdict:
    """What the plan decided for a tile value: `home` is None where the value is computed at its reader, and `order` is
    the axes, slowest first, that a load kept in shared memory is read along (its tensor's own order). `bound` is the
    load whose bounds alone decide which lanes of a kept tile are invalid (a load, or a scan of one): whether a lane
    lies inside the tensor depends on its coordinates alone, so the reader tests that load's bounds again where it
    reads, and no byte a lane is kept beside the values."""

    roots: frozenset[int]
    fused: bool
    in_place: bool
    many: bool = False
    gather: bool = False
    home: str | None = None
    fence: bool = False
    invalid: bool = False
    order: tuple[int, ...] = ()
    bound: ops.TileLoad | None = None


def _is_tile(value: Value) -> bool:
    return isinstance(value.type, TileType)


def _tile(value: Value) -> TileType:
    """The tile type of a value that is a tile."""
    kind = value.type
    assert isinstance(kind, TileType), f"{value} is a {kind}, not a tile"
    return kind


def _results(op: Op) -> tuple[Value, ...]:
    """The tiles an operation computes: all of its results that are tiles, for an operation that computes any."""
    return tuple(r for r in op.results if isinstance(op, PRODUCERS) and _is_tile(r))


def _result(op: Op) -> Value | None:
    """The tile an operation computes, None for any other operation (a loop that carries a tile computes none)."""
    return op.results[0] if isinstance(op, PRODUCERS) and op.results and _is_tile(op.results[0]) else None


class Plan:
    """What the kernel's tile values need, read once before the pass rewrites anything: who reads each value and how,
    which values are kept and where, and which stores may change what a load reads."""

    def __init__(self, kernel: Kernel, machine: Machine, pins: Pins = (), facts: tuple[Facts, ...] = ()) -> None:
        self.machine = machine
        self.pins = {(what, where): tree for what, where, tree in pins}
        self.written = kernel.written
        named = {each.name: each for each in facts}
        known = [(param.id, named[param.name]) for param in kernel.params if param.name in named]
        self.units = {param: each.unit for param, each in known if each.unit is not None}
        self.narrow = {param for param, each in known if each.narrow}
        self.launch, self.owns_grid = kernel.launch, kernel.owns_grid
        self.staged_bytes = 0
        self.threads = machine.threads
        self.table_elements = TABLE_ELEMENTS if machine.threads > 1 else SERIAL_TABLE_ELEMENTS
        self.sites: list[Site] = []
        self.producer: dict[int, Site] = {}
        self.scalar: dict[int, Op] = {}
        self.readers: dict[int, list[Reader]] = {}
        self.writes: list[tuple[int, int | None]] = []
        self.carries: dict[int, Carry] = {}
        self.defined_in: dict[int, int] = {}
        self.nonneg: set[int] = set()
        self.below: dict[int, Value] = {}
        self.verdicts: dict[int, Verdict] = {}
        self.folds: dict[int, int] = {}
        self.invalid: dict[int, bool] = {}
        self.shared_bytes = 0
        self.divergent = divergent_values(kernel.body, (), block=True, workspaces=[w.ptr for w in kernel.workspaces])
        self.local: set[int] = set()
        self.local_ops: set[int] = set()
        self.rowwise: frozenset[int] = frozenset()
        self._canon: dict[int, tuple] = {}
        self._decide(kernel)
        self.raises = any(isinstance(site.op, ops.TileRaise) for site in self.sites)

    def _decide(self, kernel: Kernel) -> None:
        """Every tile's verdict: the kernel's scalars and sites are read, its carries checked, then each site decided
        from the last back, so a value's readers are decided before it."""
        for op in walk(kernel.body):
            self.scalar.update({r.id: op for r in op.results if not _is_tile(r)})
        self._scan(kernel.body, thread_local=False)
        self.rowwise = OwnedRows(kernel, self.threads, self.local).values()
        for site in reversed(self.sites):
            for result in _results(site.op):
                self.verdicts[result.id] = self._verdict(site, result)

    def _differs(self, op: Op, *, thread_local: bool) -> bool:
        """Whether the regions of `op` run for some threads only, or with bounds that differ between them."""
        match op:
            case ops.If():
                return thread_local or op.cond in self.divergent
            case ops.For():
                return thread_local or any(v in self.divergent for v in (op.start, op.stop, op.step))
            case ops.While():
                end = op.cond.ops[-1] if op.cond.ops else None
                return thread_local or (isinstance(end, ops.Condition) and end.pred in self.divergent)
        return thread_local

    def _scan(self, region: Region, *, thread_local: bool) -> None:
        """Records every operation of `region` and of the regions inside it, in program order."""
        direct: list[Site] = []
        for op in region.ops:
            site = Site(op, id(region), len(self.sites))
            self.sites.append(site)
            direct.append(site)
            if self._is_local(op, thread_local=thread_local):
                self.local_ops.add(id(op))
                self.local.update(r.id for r in op.results if _is_tile(r))
            self._define(site)
            self._read(site)
            self._effects(op, site.order)
            inner_local = self._differs(op, thread_local=thread_local)
            if isinstance(op, ops.For):
                self._carry(op, inner_local=inner_local)
            for inner in op.regions():
                self._counts(op, inner)
                self._scan(inner, thread_local=inner_local)
        self._fold_raises(direct)

    def _is_local(self, op: Op, *, thread_local: bool) -> bool:
        """Whether one thread alone holds the tiles of `op`.

        It runs for some threads only, lies where they differ, or takes a tile one thread holds."""
        operands = [v for v in op.operands() if _is_tile(v)]
        if not (operands or any(map(_is_tile, op.results))):
            return False
        placed = (*op.starts, *op.bounds) if isinstance(op, ops.TileLoad | ops.TileStore) else ()
        return thread_local or any(v in self.divergent for v in placed) or any(v.id in self.local for v in operands)

    def _define(self, site: Site) -> None:
        """Records `site` as the source of its results, and which of its tiles can hold invalid lanes."""
        made = site.op
        if isinstance(made, REFUSED) and any(_is_tile(v) for v in (*made.results, *made.operands())):
            raise Refusal(made.head, "the tiles pass has no lowering for it yet", made.span)
        for result in made.results:
            if _is_tile(result):
                self.producer[result.id] = site
                self.invalid[result.id] = self._invalid(made)
            else:
                self.scalar[result.id] = made

    def _read(self, site: Site) -> None:
        """Records `site` as a reader of its tile operands."""
        for operand in filter(_is_tile, site.op.operands()):
            self.readers.setdefault(operand.id, []).append(Reader(site, operand))
            if _tile(operand).layout is TileLayout.FRAGMENT:
                raise Refusal(site.op.head, "a tile in a fragment layout is the matrix pass's", site.op.span)

    def _fold_raises(self, direct: list[Site]) -> None:
        """A raise over a tile folds into the next store of a tile of that shape in its region, when nothing but tile
        values and pure scalars lies between them: the element that fails is the one whose store it holds back."""
        for position, site in enumerate(direct):
            if not isinstance(site.op, ops.TileRaise):
                continue
            shape = _tile(site.op.cond).shape
            for later in direct[position + 1 :]:
                if isinstance(later.op, ops.TileStore):
                    if _tile(later.op.value).shape == shape:
                        self.folds[site.order] = later.order
                    break
                if not (isinstance(later.op, TRANSPARENT) or _result(later.op) is not None):
                    break

    def _carry(self, op: ops.For, *, inner_local: bool) -> None:
        """Records the tiles the loop `op` carries, and its index where that starts at 0 or above."""
        start = self.scalar.get(op.start.id)
        if isinstance(start, ops.Const) and isinstance(start.value, int) and start.value >= 0:
            self.nonneg.add(op.body.args[0].id)
        ragged = any(isinstance(inner, ops.TileLoad) and self._invalid(inner) for inner in walk(op.body))
        for carry in Carry.of(op):
            ids = (carry.arg.id, carry.result.id)
            self.carries.update(dict.fromkeys(ids, carry))
            self.defined_in[carry.arg.id] = id(op.body)
            if inner_local or id(op) in self.local_ops or carry.init.id in self.local:
                self.local.update(ids)
            self.invalid.update(dict.fromkeys(ids, self.invalid.get(carry.init.id, False) or ragged))

    def _effects(self, op: Op, order: int) -> None:
        match op:
            case ops.TileStore():
                self.writes.append((order, self.base(op.view)))
            case ops.Store() | ops.Atomic():
                self.writes.append((order, op.ptr.id))
            case ops.AllocShared():
                self.shared_bytes += op.count * max(op.dtype.storage_bytes, 1)

    def canon(self, value: Value) -> tuple:
        """What `value` computes, so that two values that compute the same thing (a block origin the source writes
        twice) have one key: a constant by its number, a pure operation by its kind and the keys of its operands."""
        if (found := self._canon.get(value.id)) is not None:
            return found
        op = self.scalar.get(value.id)
        match op:
            case ops.Const():
                found = ("const", repr(op.value), value.type)
            case ops.Index() | ops.Unary() | ops.Binary() | ops.Cast() | ops.Math() | ops.Select():
                parts = []
                for spec in op.schema():
                    held = getattr(op, spec.name)
                    match spec.kind:
                        case ops.FieldKind.OPERAND:
                            parts.append(None if held is None else self.canon(held))
                        case ops.FieldKind.OPERANDS:
                            parts.append(tuple(self.canon(v) for v in held))
                        case _:
                            parts.append(held)
                found = (type(op).__name__, *parts, value.type)
            case _:
                found = ("value", value.id)
        self._canon[value.id] = found
        return found

    def base(self, view: Value) -> int | None:
        """The id of the pointer a view reads, None where the view is not built here."""
        made = self.scalar.get(view.id)
        return made.ptr.id if isinstance(made, ops.MakeView) else None

    def made(self, view: Value) -> ops.MakeView:
        made = self.scalar.get(view.id)
        if not isinstance(made, ops.MakeView):
            raise Refusal("view", f"{view} is not built by a view operation in this kernel")
        return made

    def is_inside(self, made: ops.MakeView, axis: int, start: Value, extent: int) -> bool:
        """Whether the `extent` cells from `start` always lie inside `axis` of the tensor of `made`.

        They do where known numbers say so, as of the even pieces of a row, and where the one cell is the block's own
        coordinate along a grid of as many blocks, or an index that a loop counts up to as many: a row of
        `items(len(x))` is a row of `x`.
        A branch around each read of 5,000 such rows took an R9700 703 us where 94 do (2026-12-25)."""
        whole = made.extents[axis]
        first, total = self._number(start), self._number(whole)
        if first is not None and total is not None:
            return 0 <= first <= total - extent
        if total is not None and self.owns_grid and (top := self.bound(start)) is not None:
            unwrapped = top < 1 << element(start.type).bits - 1
            return unwrapped and top + extent <= total and self.nonnegative(start)
        return extent == 1 and self._is_row(made, self._source(start), whole)

    def _is_row(self, made: ops.MakeView, cell: Value, whole: Value) -> bool:
        """Whether the index `cell` counts up to the extent `whole` of the tensor of `made`."""
        if (stop := self.below.get(cell.id)) is not None:
            counted = element(cell.type).kind is Kind.UINT or cell.id in self.nonneg
            return counted and self._is_extent(stop, whole, narrow=made.ptr.id in self.narrow)
        place = self.scalar.get(cell.id)
        if not (self.owns_grid and isinstance(place, ops.Index) and place.kind is IndexKind.BLOCK_ID):
            return False
        blocks = dict(zip(Axis, self.launch.grid, strict=False)).get(place.axis)
        return blocks is not None and self._is_same(blocks, whole)

    def bound(self, value: Value) -> int | None:
        """The largest value an index expression takes, when each of its terms has one: a constant, a block index under
        a grid of known extent, a thread index under a block of known threads, and their casts, sums and products."""
        match self.scalar.get(value.id):
            case ops.Const(value=int() as number):
                return number
            case ops.Index(kind=IndexKind.BLOCK_ID | IndexKind.THREAD_ID as kind, axis=axis):
                extents = self.launch.grid if kind is IndexKind.BLOCK_ID else self.launch.block
                position = list(Axis).index(axis)
                if position >= len(extents):
                    return 0
                extent = self.bound(extents[position])
                return None if extent is None else extent - 1
            case ops.Cast(x=x):
                return self.bound(x)
            case ops.Binary(op=Arith.ADD | Arith.MUL as how, lhs=lhs, rhs=rhs):
                left, right = self.bound(lhs), self.bound(rhs)
                if left is None or right is None:
                    return None
                return left + right if how is Arith.ADD else left * right
        return None

    def nonnegative(self, value: Value) -> bool:
        """Whether a slice start is never negative: a non-negative constant, a block or thread index, a loop index
        that starts at one, or such terms added or multiplied."""
        if value.id in self.nonneg:
            return True
        made = self.scalar.get(value.id)
        match made:
            case ops.Const(value=number):
                return isinstance(number, int) and number >= 0
            case ops.Index():
                return True
            case ops.Cast(x=x):
                return element(x.type).kind is Kind.UINT or self.nonnegative(x)
            case ops.Binary(op=Arith.ADD | Arith.MUL, lhs=lhs, rhs=rhs):
                return self.nonnegative(lhs) and self.nonnegative(rhs)
        return False

    def _is_extent(self, stop: Value, whole: Value, *, narrow: bool) -> bool:
        """Whether a loop's `stop` is the extent `whole`, which 32 bits hold where the tensor is `narrow`."""
        cast = self.scalar.get(stop.id)
        kept = isinstance(cast, ops.Cast) and cast.x == whole and element(stop.type).bits >= 32
        return self._is_same(stop, whole) or (narrow and kept)

    def _counts(self, op: Op, region: Region) -> None:
        """Records what the loop `op` counts its index up to, before its body `region` is read."""
        match op:
            case ops.For(stop=stop, step=step) if region is op.body and (self._number(step) or 0) > 0:
                self.below[region.args[0].id] = stop
            case ops.While(cond=cond) if region is op.body and isinstance(end := cond.ops[-1], ops.Condition):
                test = self.scalar.get(end.pred.id)
                if isinstance(test, ops.Binary) and test.op is Arith.LT and test.lhs in end.values:
                    index = region.args[end.values.index(test.lhs)].id
                    self.below[index] = test.rhs
                    self.nonneg.update([index] if "items" in dict(op.attrs) else ())

    def _is_same(self, one: Value, other: Value) -> bool:
        """Whether two counts are one number: the same constant, or the same value but for its width."""
        numbers = self._number(one), self._number(other)
        return numbers[0] == numbers[1] if None not in numbers else self._source(one) == self._source(other)

    def _number(self, value: Value) -> int | None:
        """The integer a value is known to be."""
        match self.scalar.get(value.id):
            case ops.Const(value=int(number)) if not isinstance(number, bool):
                return number
        return None

    def _source(self, value: Value) -> Value:
        """What a count holds before the casts that keep each number of its type."""
        match self.scalar.get(value.id):
            case ops.Cast(x=x) if element(x.type).is_int and element(x.type).bits <= element(value.type).bits:
                return self._source(x)
        return value

    def _access(self, op: Op, operand: Value) -> str:
        """How `op` reads `operand`."""
        match op:
            case ops.TileStore() | ops.TileRaise() | ops.TileScan() | ops.For() | ops.Yield() | ops.If():
                return Access.IN_PLACE
            case ops.TileReduce():
                if operand == op.x and self.reads_in_place(op):
                    return Access.IN_PLACE
                return Access.FOLD
            case ops.Transpose() | ops.Flip() | ops.Reshape():
                return Access.GATHER
            case ops.Broadcast() if {op.x.id, op.results[0].id} <= self.rowwise:
                return Access.IN_PLACE
            case ops.Repeat() | ops.Broadcast() | ops.Windows():
                return Access.MANY
            case ops.Pad(before=before, after=after) if any(before) or any(after):
                return Access.GATHER
            case _ if isinstance(op, (*ELEMENTWISE, ops.Pad)):
                result, held = _tile(op.results[0]), _tile(operand)
                if held.shape != result.shape:
                    return Access.MANY
                return Access.IN_PLACE if held.layout is result.layout else Access.GATHER
        raise Refusal(
            op.head, f"a tile is read by an operation the tiles pass does not know ({type(op).__name__})", op.span
        )

    def dist(self, value: Value, root: Op | None = None) -> Distribution:
        """How the lanes of the block hold the tile `value` (read or written by `root`): its size class says how many
        lanes take it, and a thread's own tile is held whole by one lane with no copies."""
        tile = _tile(value)
        if value.id in self.local or (root is not None and id(root) in self.local_ops):
            return Distribution(tile.shape, 1, tile.layout, True)
        if value.id in self.rowwise:
            return Distribution(tile.shape, self.threads, TileLayout.BLOCKED)
        lanes = min(self.machine.lanes(self.machine.size_class(prod(tile.shape))), self.threads)
        is_run = (
            tile.layout is TileLayout.CYCLIC
            and lanes == self.threads
            and prod(tile.shape[:-1]) == 1
            and prod(tile.shape) % (lanes * REGISTER_RUN) == 0
        )
        return Distribution(tile.shape, lanes, tile.layout, run=REGISTER_RUN if is_run else 1)

    def fold_lanes(self, op: ops.TileReduce) -> int:
        """The lanes a fold along the axes of `op` takes.

        One where a replay pins its tree, which one thread folds, and where a lane holds the rows it folds. A group
        where the fold makes several values, which the groups share out (`spread`): the block would fold them one after
        another, each with barriers of its own. Sums of 16 columns of 300 values in 100 rows took an M4 Pro 81 us by
        the block and 4.4 by groups, and an RTX 5080 6.9 and 2.5 (2026-12-25). A block of one group has no groups to
        share them, so its lanes do where they are more than a thread holds."""
        if id(op) in self.local_ops or self.pin(op) is not None or self.owned(op) or self._folds_whole(op):
            return 1
        extent, made = prod(_tile(op.x).shape[axis] for axis in op.axes), op.results[0].type
        lanes = min(self.machine.lanes(self.machine.size_class(extent)), self.threads)
        outputs = prod(made.shape) if isinstance(made, TileType) else 1
        if self.machine.groups == 1:
            return 1 if outputs > self.table_elements else lanes
        return min(lanes, self.machine.group_width) if outputs > 1 else lanes

    def _folds_whole(self, op: ops.TileReduce) -> bool:
        """Whether each thread folds whole outputs, where the lanes of a group could split each output.

        Along a leading axis a fold strides through memory. The lanes that split it read a line each for one value,
        where threads with an output each read the same line: the means of 512 tokens of 768 halves in 300 rows took an
        M4 Pro 10.1 ms by groups and 1.0 by threads. Along the last axis a thread walks a line of its own and waits for
        no collective, which pays for lines of up to `Target.lone_bytes` where every thread has an output and reads no
        more than in a group: 1,000 queries over 2,000 keys of 64 took an R9700 0.93 ms by groups of 128 threads and
        0.25 by threads (2026-12-25)."""
        tile, made, machine = _tile(op.x), op.results[0].type, self.machine
        nbytes = loaded_bytes(op.x, self._loader)
        if not isinstance(made, TileType) or not nbytes:
            return False
        extent, outputs = prod(tile.shape[axis] for axis in op.axes), prod(made.shape)
        alone = extent * ceildiv(outputs, self.threads)
        split = ceildiv(extent, machine.group_width) * ceildiv(outputs, max(1, machine.groups))
        if len(tile.shape) - 1 not in op.axes:
            line = min(tile.shape[-1], LINE_BYTES // nbytes)
            return STRIDE_MARGIN * alone < split * line
        lone = extent <= machine.target.lone_values(nbytes) and outputs >= self.threads
        return lone and alone <= SPLIT_MARGIN * split

    def _loader(self, value: Value) -> Op | None:
        """The operation that makes `value`, None for a load of memory that is no tensor's."""
        maker = self.producer[value.id].op if value.id in self.producer else None
        return None if isinstance(maker, ops.TileLoad) and self.space(maker.view) is not Space.GLOBAL else maker

    def owned(self, op: Op) -> bool:
        """Whether each lane folds the rows it holds, and keeps what it folds of them."""
        return isinstance(op, ops.TileReduce) and {op.x.id, op.results[0].id} <= self.rowwise

    def pin(self, op: Op) -> Tree | None:
        """The tree a replay pins the reduction `op` to, None where it pins none."""
        if not self.pins or not isinstance(op, ops.TileReduce):
            return None
        return self.pins.get((_fold_name(op), self.written(op.span)))

    def space(self, view: Value) -> Space:
        """The memory space of the tensor a view looks at."""
        pointer = self.made(view).ptr.type
        assert isinstance(pointer, PtrType), "a view looks at a pointer"
        return pointer.space

    def aligned(self, ptr: Value, width: int) -> int:
        """The bytes a vector access of `width` elements keeps at a multiple of `width` elements into `ptr`, 0 where
        that is no more than the element's own: a block-shared array starts on `SHARED_ALIGNMENT` bytes, a tensor the
        launch passes (a pointer no operation made) on the bytes its target passes every tensor pointer on, and any
        other pointer on none known."""
        pointer = ptr.type
        assert isinstance(pointer, PtrType)
        made = self.scalar.get(ptr.id)
        passed = made is None and pointer.space is Space.GLOBAL
        start = SHARED_ALIGNMENT if isinstance(made, ops.AllocShared) else self.machine.target.tensor_alignment * passed
        return min(width * pointer.dtype.storage_bytes, start)

    def unit_axis(self, op: ops.TileLoad | ops.TileStore) -> int | None:
        """The axis of the tile of `op` along which its tensor steps one element.

        None where no axis of the tile does or the launch's layout class names none."""
        unit = self.units.get(self.made(op.view).ptr.id)
        axes = [axis for axis, squeezed in enumerate(op.squeezed) if not squeezed]
        return axes.index(unit) if unit in axes else None

    def transposed(self, load: ops.TileLoad, roots: set[int], *, in_place: bool) -> tuple[int, ...]:
        """The axes, slowest first, that a block reads the tile of `load` along from a transposed tensor.

        That is the way to read it when the tensor steps along an axis of the tile other than the last, so lanes that
        run along the last would each read a line of memory of their own, and every reader is a store that steps along
        the last, which lanes write whole lines of. The tile is kept in shared memory, written along the load's own axis
        and read along the store's, in a few kilobytes. Empty where none of that holds."""
        tile = _tile(load.results[0])
        unit = self.unit_axis(load)
        last = len(tile.shape) - 1
        size = prod(tile.shape) * max(tile.dtype.storage_bytes, 1)
        if (
            not in_place
            or load.results[0].id in self.local
            or unit is None
            or unit == last
            or self.space(load.view) is not Space.GLOBAL
            or prod(tile.shape) < self.threads
            or self.staged_bytes + size > STAGED_BYTES
            or not roots
            or not all(
                isinstance(store := self.sites[root].op, ops.TileStore)
                and self.unit_axis(store) == last
                and _tile(store.value).shape == tile.shape
                for root in roots
            )
        ):
            return ()
        self.staged_bytes += size
        return (*(axis for axis in range(last + 1) if axis != unit), unit)

    def run_loads(self, value: Value) -> tuple[ops.TileLoad, ...]:
        """The loads of global tensors that computing `value` reads at each element's own coordinates, through the
        elementwise operations and pads of its shape that are computed where they are read: what a run of registers
        can move as vectors before it computes its elements."""
        shape = _tile(value).shape
        loads: list[ops.TileLoad] = []
        seen: set[int] = set()

        def walk(v: Value, *, root: bool = False) -> None:
            verdict = self.verdicts.get(v.id)
            if not _is_tile(v) or v.id in seen or _tile(v).shape != shape or not (root or (verdict and verdict.fused)):
                return
            seen.add(v.id)
            site = self.producer.get(v.id)
            match None if site is None else site.op:
                case ops.TileLoad() as load if self.space(load.view) is Space.GLOBAL:
                    d = element(self.made(load.view).ptr.type)
                    if not (d.sub_byte or d.part is not None or (d.is_int and d.bits < 8)):
                        loads.append(load)
                case op if isinstance(op, (*ELEMENTWISE, ops.Pad)):
                    for operand in op.operands():
                        walk(operand)

        walk(value, root=True)
        return tuple(loads)

    def vector_loads(self, value: Value) -> tuple[ops.TileLoad, ...] | None:
        """The loads a stored `value` is computed from, or None where a vector run cannot hold it: every node of it
        must compute an element of the stored shape from its own element (an elementwise operation, a constant fill, a
        load of a global tensor, a broadcast read from an addressable home), be computed where it is read, and be
        few."""
        shape = _tile(value).shape
        seen: set[int] = set()
        loads: list[ops.TileLoad] = []

        def works(v: Value) -> bool:
            if not _is_tile(v) or v.id in seen:
                return True
            seen.add(v.id)
            site, verdict = self.producer.get(v.id), self.verdicts.get(v.id)
            if site is None or verdict is None or not verdict.fused or _tile(v).shape != shape:
                return False
            match site.op:
                case ops.TileLoad() as load:
                    loads.append(load)
                    return self.space(load.view) is Space.GLOBAL
                case ops.Fill():
                    return True
                case ops.Broadcast(x=x) if isinstance(self.producer[x.id].op, ADDRESSABLE):
                    return True
            return (
                isinstance(site.op, ELEMENTWISE)
                and len(seen) <= VECTOR_OPS
                and all(works(operand) for operand in site.op.operands())
            )

        return tuple(loads) if works(value) and loads else None

    def spread(self, op: ops.TileReduce) -> bool:
        """Whether the outputs of a reduction are shared out over workers (a thread, or a group, takes a row at a time)
        instead of every thread folding all of them: the fold takes less than the block, the workers divide the block,
        and there are several outputs."""
        lanes = self.fold_lanes(op)
        result = op.results[0].type
        return (
            id(op) not in self.local_ops
            and lanes < self.threads
            and self.threads % lanes == 0
            and isinstance(result, TileType)
            and prod(result.shape) > 1
        )

    def _is_shared_out(self, op: Op) -> bool:
        """Whether each thread makes only a part of what `op` makes, which the block then shares."""
        return isinstance(op, ops.TileReduce) and self.spread(op)

    def tree(self, op: ops.TileReduce) -> bool:
        """Whether the fold of `op` splits each row over the lanes and combines their partials."""
        dtype = _tile(op.x).dtype
        joins = op.op is CombineOp.COUNT or dtype in TREE_DTYPES or (dtype.is_int and dtype.bits <= 32)
        return self.fold_lanes(op) > 1 and joins

    def reads_in_place(self, op: ops.TileReduce) -> bool:
        """Whether the thread that folds its share of a row holds that share in its own registers: the rows are its own,
        or the folded axes are the last, the layout cyclic and a row is whole lanes (or the operand is one row)."""
        tile, lanes = _tile(op.x), self.fold_lanes(op)
        rank, extent = len(tile.shape), prod(tile.shape[axis] for axis in op.axes)
        return self.owned(op) or (
            self.tree(op)
            and tile.layout is TileLayout.CYCLIC
            and self.dist(op.x).lanes == lanes
            and op.axes == tuple(range(rank - len(op.axes), rank))
            and (extent == prod(tile.shape) or extent % lanes == 0)
        )

    def lends(self, init: Value, op: ops.For) -> bool:
        """Whether the loop `op` reads `init` last and once, in the region that defines it, so the tile it carries from
        `init` may take its home: no read through a fused expression comes later, inside the loop or after it."""
        loop = next((reader.site for reader in self.readers.get(init.id, ()) if reader.site.op is op), None)
        defined = self.producer[init.id].region if init.id in self.producer else self.defined_in.get(init.id)
        return (
            loop is not None
            and defined == loop.region
            and sum(value.id == init.id for value in op.inits) == 1
            and max(self.reads(init)[0]) == loop.order
        )

    def reads(self, value: Value) -> tuple[set[int], bool, bool, bool]:
        """The roots, in-place reads, broadcasts and gathers, including reads through fused expressions."""
        roots: set[int] = set()
        in_place, many, gather = True, False, False
        for reader in self.readers.get(value.id, ()):
            consumer = _result(reader.site.op)
            decided = self.verdicts.get(consumer.id) if consumer is not None else None
            hop = self._access(reader.site.op, reader.value)
            if decided is not None and decided.home == "table" and not isinstance(reader.site.op, ops.TileReduce):
                hop = Access.FOLD
            in_place &= hop is Access.IN_PLACE
            many |= hop is Access.MANY
            gather |= hop is Access.GATHER
            if decided is not None and decided.fused:
                roots |= decided.roots
                in_place &= decided.in_place
                many |= decided.many
                gather |= decided.gather
            else:
                roots.add(self.folds.get(reader.site.order, reader.site.order))
        return roots, in_place, many, gather

    def _verdict(self, site: Site, value: Value) -> Verdict:
        """Choose a home after the consumers have decided where they read this value."""
        roots, in_place, many, gather = self.reads(value)
        if not roots:
            return Verdict(frozenset(), True, True)
        op, invalid = site.op, self.invalid[value.id]
        roots_ = frozenset(roots)
        if isinstance(op, ops.Fill | ops.Arange):
            return Verdict(roots_, True, in_place, many, gather)
        if isinstance(op, ops.TileScan):
            if id(op) in self.local_ops and prod(_tile(value).shape) > self.table_elements:
                raise Refusal(
                    "tile.scan", f"a thread scans at most {self.table_elements} elements that it alone holds", op.span
                )
            bound = self.bounded_by(value) if invalid else None
            return Verdict(roots_, False, in_place, many, gather, "scan", invalid=invalid, bound=bound)
        if self.owned(op):
            home = "registers" if in_place else "shared"
            return Verdict(roots_, fused=False, in_place=in_place, many=many, gather=gather, home=home, invalid=invalid)
        if isinstance(op, ops.TileReduce):
            if self.spread(op):
                return Verdict(roots_, False, in_place, many, gather, "rows", invalid=invalid)
            if prod(_tile(value).shape) > self.table_elements:
                raise Refusal(
                    "tile.reduce", f"it has more than {self.table_elements} outputs, which a thread holds", op.span
                )
            return Verdict(roots_, False, in_place, many, gather, "table", invalid=invalid)
        if isinstance(op, ops.Broadcast) and isinstance(self.producer[op.x.id].op, ADDRESSABLE):
            return Verdict(roots_, True, in_place, many, gather, invalid=invalid)
        if not gather and self.positional(value):
            return Verdict(roots_, True, in_place, many, gather, invalid=invalid)
        fence, order = False, ()
        if isinstance(op, ops.TileLoad):
            fence = not self._can_wait(site, roots, in_place=in_place)
            ahead = (dict(op.attrs).get("ahead", False) or len(roots) > 1) and (
                in_place and self.dist(value).registers <= MAX_REGISTERS
            )
            order = self.transposed(op, roots, in_place=in_place) if not gather else ()
            if not (fence or gather or ahead or order):
                return Verdict(roots_, True, in_place, many, gather, invalid=invalid)
        elif not (many or gather) and (
            self.of_load(site, value, roots, in_place=in_place)
            or (
                all(self.sites[root].region == site.region for root in roots)
                and (len(roots) == 1 or self.recomputes(site, value, in_place=in_place))
            )
        ):
            return Verdict(roots_, True, in_place, many, gather, invalid=invalid)
        thread_own = value.id in self.local
        if order:
            home = "shared"
        elif in_place and (thread_own or self.dist(value).registers <= MAX_REGISTERS):
            home = "registers"
        elif thread_own or (prod(_tile(value).shape) <= REPLICATED_ELEMENTS and not self._is_shared_out(site.op)):
            home = "table"
        else:
            home = "shared"
        return Verdict(
            roots_,
            fused=False,
            in_place=in_place,
            many=many,
            gather=gather,
            home=home,
            fence=fence,
            invalid=invalid,
            order=order,
            bound=self.bounded_by(value) if invalid and home != "registers" else None,
        )

    def of_load(self, site: Site, value: Value, roots: Collection[int], *, in_place: bool) -> bool:
        """Whether `value` is one operation on one load that its readers may read where they are.

        It is the load in another type or scale, so a reader in a later loop computes it there as it reads the load
        itself: kept, a float16 query row a dot read at each key made the dot read its keys one checked element at a
        time, where the float32 row, a bare load, let it read vectors (an RTX 5080's 512 by 512 keys 305 us against
        104, and 57 once read in place). A value that fits the registers of the thread that reads it stays there."""
        if not isinstance(site.op, ELEMENTWISE) or (in_place and self.dist(value).registers <= MAX_REGISTERS):
            return False
        tiles = [operand for operand in site.op.operands() if _is_tile(operand)]
        under = self.producer.get(tiles[0].id) if len(tiles) == 1 else None
        return (
            under is not None and isinstance(under.op, ops.TileLoad) and self._can_wait(under, roots, in_place=in_place)
        )

    def recomputes(self, site: Site, value: Value, *, in_place: bool) -> bool:
        """Whether `value`, which several loops read, is computed again in each, not kept."""
        if in_place and self.dist(value).registers <= MAX_REGISTERS:
            return False
        return isinstance(site.op, ELEMENTWISE) and self.cost(value) <= RECOMPUTE_OPS

    def bounded_by(self, value: Value) -> ops.TileLoad | None:
        """The load whose bounds alone decide which lanes of `value` are valid, at the same coordinates: its own load,
        or the operand of a scan, which keeps each lane where it was."""
        match self.producer[value.id].op:
            case ops.TileLoad() as load:
                return load
            case ops.TileScan(x=x):
                return self.bounded_by(x)
        return None

    def positional(self, value: Value) -> bool:
        """Whether `value` is a few elementwise operations over fills and ranges alone, so a function of its
        coordinates: a reader computes it where it reads, at coordinates several elements share too (a broadcast),
        as it does a range itself."""

        def works(v: Value) -> bool:
            if not _is_tile(v):
                return True
            site = self.producer.get(v.id)
            if site is None or isinstance(site.op, ops.Fill | ops.Arange):
                return site is not None
            return isinstance(site.op, ELEMENTWISE) and all(map(works, site.op.operands()))

        site = self.producer.get(value.id)
        return (
            site is not None
            and isinstance(site.op, ELEMENTWISE)
            and self.cost(value) <= RECOMPUTE_OPS
            and all(map(works, site.op.operands()))
        )

    def cost(self, value: Value) -> int:
        """The operations that computing `value` takes per element: the elementwise operations under it, down to the
        values that are read, not computed (a load, a fill and any other tile count one each)."""
        seen: set[int] = set()

        def walk_(v: Value) -> None:
            if not _is_tile(v) or v.id in seen:
                return
            seen.add(v.id)
            site = self.producer.get(v.id)
            if site is not None and isinstance(site.op, ELEMENTWISE):
                for operand in site.op.operands():
                    walk_(operand)

        walk_(value)
        return len(seen)

    def _invalid(self, op: Op) -> bool:
        """Whether a lane of the value `op` defines can be invalid: a load past the edge of its tensor reads zero, and
        an operation is invalid where an operand is."""
        match op:
            case ops.TileLoad():
                made = self.made(op.view)
                return not is_shared(made.ptr.type) and (
                    any(bound is not None for bound in op.bounds)
                    or not all(
                        self.is_inside(made, axis, *cell)
                        for axis, cell in enumerate(zip(op.starts, op.extents, strict=True))
                    )
                )
            case ops.TileReduce():
                return self.invalid.get(op.x.id, False)
            case ops.Fill() | ops.Arange() | ops.Pad():
                return False
        return any(self.invalid.get(v.id, False) for v in op.operands() if _is_tile(v))

    def _can_wait(self, site: Site, roots: Collection[int], *, in_place: bool) -> bool:
        """Whether the load at `site` can wait until its readers: nothing writes its elements in between."""
        load = site.op
        assert isinstance(load, ops.TileLoad)
        base = self.base(load.view)
        return not any(
            self._is_written(site, root, base) or self._overwrites(root.op, load, in_place=in_place)
            for root in (self.sites[order] for order in roots)
        )

    def _is_written(self, site: Site, root: Site, base: int | None) -> bool:
        """Whether a write between `site` and its reader `root` may reach the tensor at `base`.

        A reader in another region may be in a loop, so there any write after `site` counts."""
        here = root.region == site.region
        return any(
            site.order < order and (order < root.order or not here) and (None in (target, base) or target == base)
            for order, target in self.writes
        )

    def _overwrites(self, root: Op, load: ops.TileLoad, *, in_place: bool) -> bool:
        """Whether `root` may store over elements of `load` that another thread still reads.

        A store of each element where its own thread read it, `in_place` and at the same place, does not."""
        if not isinstance(root, ops.TileStore):
            return False
        base = self.base(load.view)
        if base is not None and self.base(root.view) != base:
            return False
        return not (in_place and ops.tile_place(root) == ops.tile_place(load))


class Lowering(Rewriter):
    """Rewrites the kernel with the plan: a tile operation emits nothing where it is defined unless it is kept, and a
    store, a carried value or a yield is a loop over the elements of its tile."""

    def __init__(self, plan: Plan, context: Context) -> None:
        self.plan = plan
        self.threads = context.threads
        self.wide_store_bytes, self.paced_bytes = context.target.wide_store_bytes, context.target.paced_bytes
        self.fills_threads, self.walks_rows = context.target.fills_threads, context.target.walks_rows
        self.shared_budget = context.target.shared_bytes
        self.shared_used = plan.shared_bytes
        self.hoisted: list[Op] = []
        self.consts: dict[tuple[str, Type], Value] = {}
        self.known: dict[int, ConstValue] = {}
        self.homes: dict[int, Home] = {}
        self.carry_registers: dict[int, Registers] = {}
        self.memo: list[dict[tuple[int, tuple[int, ...]], Element]] = [{}]
        self.made: list[dict[tuple, Value]] = [{}]
        self.formed: dict[int, tuple[Arith, Value, Value]] = {}
        self.counting: set[int] = set()
        self.loads: list[dict[tuple, Element]] = [{}]
        self.near: Sequence[tuple[Value, ...]] = ()
        self.frame: Frame | None = None
        self.carriers: list[tuple[Carry, ...] | None] = []
        self.notes: list[Decision] = []
        self.pending: list[ops.TileRaise] = []
        self._thread: Value | None = None

    def run(self, kernel: Kernel) -> Kernel:
        lowered = super().run(kernel)
        body = Region(lowered.body.args, (*self.hoisted, *lowered.body.ops))
        return prune(replace(lowered, body=body, decisions=(*lowered.decisions, *self.notes)))

    def visit(self, op: Op) -> None:
        if isinstance(op, ops.Const):
            self.known[op.results[0].id] = op.value
        if not isinstance(op, TRANSPARENT) and _result(op) is None:
            self.flush()
        if (tile := _result(op)) is not None:
            self.define(op, tile)
        else:
            super().visit(op)

    def rewrite_region(self, region: Region, args: Sequence[Value] | None = None) -> Region:
        """As the rewriter does, but a raise that waits for a store is checked before its region ends, and what the
        region computes is not reused outside it."""
        with self.builder.region(region.args if args is None else args) as scope, self.scope():
            outer, self.pending = self.pending, []
            for op in region.ops:
                self.visit(op)
            self.flush()
            self.pending = outer
        return scope.region

    def visit_TileRaise(self, op: ops.TileRaise) -> None:
        self.pending.append(op)

    def flush(self) -> None:
        """Checks the waiting tile raises, each in a loop of its own."""
        waiting, self.pending = self.pending, []
        for op in waiting:
            with self.builder.at(op.span):
                dist = self.plan.dist(op.cond, op)
                self.elements(dist, lambda frame, op=op: self.raise_element(op, frame.coords))

    def raise_element(self, op: ops.TileRaise, coords: tuple[Value, ...]) -> None:
        """The check of one element: where its flag is true and its lane is valid, it fails with the values of the
        element, and holds back what the lane does for that element after."""
        flag = self.element(op.cond, coords)
        first = self.first_copy(self.plan.dist(op.cond, op))
        with self.builder.at(op.span), self.when(self.conjoin(flag.value, flag.valid, first)):
            values = [self.element(v, coords).value if _is_tile(v) else self.lookup(v) for v in op.values]
            self.builder.emit(ops.Raise(op.site, tuple(values), True, attrs=ELEMENT_SCOPE))

    def visit_MakeView(self, op: ops.MakeView) -> None:
        """A view is read where it is used (`Plan.made`), so no operation stays for it."""

    def visit_ViewDim(self, op: ops.ViewDim) -> None:
        self.bind(op.results[0], self.plan.made(op.view).extents[op.axis])

    def visit_TileReduce(self, op: ops.TileReduce) -> None:
        """A reduction to a scalar: the total, the same in every thread."""
        with self.builder.at(op.span):
            self.bind(op.results[0], self.fold(op, (), self.const(0, INDEX)))

    def visit_TileStore(self, op: ops.TileStore) -> None:
        tile = _tile(op.value)
        dist = self.plan.dist(op.value, op)
        self.note(op, f"store of a tile {list(tile.shape)}", dist)

        checks = [r for r in self.pending if _tile(r.cond).shape == tile.shape]
        self.pending = [r for r in self.pending if r not in checks]
        self.flush()

        def write(frame: Frame) -> None:
            for check in checks:
                self.raise_element(check, frame.coords)
            held = self.element(op.value, frame.coords)
            made = self.plan.made(op.view)
            where, inside = self.cells(made, op, frame.coords)
            stored, valid = self.stored(op, held)
            with self.when(self.conjoin(self.first_copy(dist), valid, *inside)):
                self.builder.store(made.ptr, where, stored)

        with self.builder.at(op.span):
            loads = None if checks else self.plan.vector_loads(op.value)
            width = self.vector_width(op, dist, loads) if loads else 1
            if width > 1:
                assert loads is not None
                if dict(op.attrs).get("async", False) and len(loads) == 1 and op.value in loads[0].results:
                    self.async_store(op, dist, width, loads[0])
                else:
                    self.vector_store(op, dist, width, loads)
            elif dist.run > 1 and not checks:
                verdict = self.plan.verdicts.get(op.value.id)
                loads = self.plan.run_loads(op.value) if verdict and verdict.fused else ()
                self.vector_store(op, dist, dist.run, loads)
            else:
                self.elements(dist, write)

    def stored(self, op: ops.TileStore, held: Element) -> tuple[Value, Value | None]:
        """The value of `held` that the store `op` writes, and the condition under which it writes: a stage
        (`zero_invalid`) writes zero where the element is invalid and so always, any other store writes only a valid
        element."""
        if dict(op.attrs).get("zero_invalid", False) and held.valid is not None:
            dtype = element(held.value.type)
            zero = self.const(0.0 if dtype.is_float else 0, dtype)
            return self.builder.select(held.valid, held.value, zero), None
        return held.value, held.valid

    def access_run(self, row: int, share: int, widest: int) -> int:
        """The consecutive elements of a `row` that one vector access moves, of at most `widest` bytes each.

        It is the target's widest vector that divides the row and, where the target `fills_threads`, one that fits the
        `share` of the elements that each thread has. SPIR-V has no vector of more than `VECTOR_VALUES`."""
        most = share if self.fills_threads else row
        width = min(self.wide_store_bytes // widest, VECTOR_VALUES)
        while width > 1 and (row % width or width > most):
            width //= 2
        return max(width, 1)

    def vector_width(self, op: ops.TileStore, dist: Distribution, loads: tuple[ops.TileLoad, ...]) -> int:
        """The elements of a row one vector access of the store moves, 1 for one at a time.

        It is `access_run` in a tile every lane of the block shares, over whole-byte numbers, and a run of `STAGE_RUN`
        into shared memory."""
        tile = _tile(op.value)
        if dist.lanes < self.threads or dist.layout is not TileLayout.CYCLIC:
            return 1
        dtypes = [element(self.plan.made(view).ptr.type) for view in (op.view, *(load.view for load in loads))]
        if any(d.sub_byte or d.part is not None or (d.is_int and d.bits < 8) for d in dtypes):
            return 1
        widest = max(d.storage_bytes for d in dtypes)
        if self.plan.space(op.view) is Space.SHARED and widest <= 4 and self.wide_store_bytes > 1:
            return gcd(STAGE_RUN, tile.shape[-1])
        return self.access_run(tile.shape[-1], dist.elements // dist.lanes, widest)

    def vector_store(self, op: ops.TileStore, dist: Distribution, width: int, loads: tuple[ops.TileLoad, ...]) -> None:
        """The store as runs of `width` consecutive elements of a row, one vector access each.

        A tile that lies whole inside the tensors, which is checked once for the tile, moves every run as a vector with
        no check of its own; any other tile checks each run. Where `dist` holds runs of `width`, a run's elements are
        the registers of one run, so a tile kept in registers is read in place; such a tile can hold invalid lanes
        inside whole tensors (a fold's rows that no lane of its operand reached), so a run moves as a vector only where
        its elements are valid."""
        b, tile = self.builder, _tile(op.value)
        runs = Distribution((*tile.shape[:-1], tile.shape[-1] // width), dist.lanes, tile.layout)

        def run(frame: Frame, *, checked: bool) -> None:
            each = self.run_places(frame, width)
            whole = self.conjoin(*(self.whole_run(view, each) for view in (op, *loads))) if checked else None
            for load in dict.fromkeys(loads):
                self.preload(load, each, whole)
            held: list[Element] = []
            with self.nearby(each):
                for k, coords in enumerate(each):
                    saved = self.frame
                    if dist.run == width:
                        first = self.arith(Arith.MUL, frame.register, self.const(width, INDEX))
                        self.frame = Frame(dist, self.arith(Arith.ADD, first, self.const(k, INDEX)), coords)
                    held.append(self.element(op.value, coords))
                    self.frame = saved
            stores = [self.stored(op, one) for one in held]
            made = self.plan.made(op.view)

            def vector() -> tuple[Value, ...]:
                where, _ = self.cells(made, op, each[0])
                packed = b.pack([value for value, _ in stores])
                align = self.plan.aligned(made.ptr, width)
                b.emit(ops.Store(made.ptr, where, packed, attrs=(("align", align),) if align else ()))
                return ()

            def single() -> tuple[Value, ...]:
                for coords, (stored, valid) in zip(each, stores, strict=True):
                    where, inside = self.cells(made, op, coords)
                    with self.when(self.conjoin(valid, *inside)):
                        b.store(made.ptr, where, stored)
                return ()

            with self.when(self.first_copy(dist)):
                self.choose(self.conjoin(whole, *(valid for _, valid in stores)), vector, single, ())

        entire = self.conjoin(*(self.whole_tile(view, tile, width) for view in (op, *dict.fromkeys(loads))))
        self.by_runs(runs, entire, run, TRIP_RUNS)

    def run_places(self, frame: Frame, width: int) -> list[tuple[Value, ...]]:
        """The coordinates of the `width` elements of a run, one after another along the last axis."""
        *lead, last = frame.coords
        first = self.arith(Arith.MUL, last, self.const(width, INDEX))
        return [(*lead, self.arith(Arith.ADD, first, self.const(k, INDEX))) for k in range(width)]

    def by_runs(self, runs: Distribution, entire: Value | None, run: Callable[..., None], trip: int) -> None:
        """Move each run of a tile, `trip` at once with no check of their own where the tile is `entire`."""

        def sweep(*, checked: bool) -> Callable[[], tuple[Value, ...]]:
            def go() -> tuple[Value, ...]:
                self.elements(runs, lambda frame: run(frame, checked=checked), trip=1 if checked else trip)
                return ()

            return go

        self.choose(entire, sweep(checked=False), sweep(checked=True), ())

    def async_store(self, op: ops.TileStore, dist: Distribution, width: int, load: ops.TileLoad) -> None:
        """The store of a tile of device memory into a stage as asynchronous copies: each whole run of `width`
        elements moves from global to shared memory in pieces of 16, 8 or 4 bytes with no register between, and
        arrives later (the pass that asked for it waits for the group and synchronizes). A tile that lies whole inside
        the tensor, which is checked once for the tile, copies every run with no check of its own; a run of any
        other tile takes the guarded load and store of any stage where it is at an edge, which zero what lies
        outside."""
        b, tile = self.builder, _tile(op.value)
        runs = Distribution((*tile.shape[:-1], tile.shape[-1] // width), dist.lanes, tile.layout)
        target, source = self.plan.made(op.view), self.plan.made(load.view)
        size = element(source.ptr.type).storage_bytes

        def run(frame: Frame, *, checked: bool) -> None:
            each = self.run_places(frame, width)
            whole = self.conjoin(self.whole_run(op, each), self.whole_run(load, each)) if checked else None

            def copies() -> tuple[Value, ...]:
                to, _ = self.cells(target, op, each[0])
                at, _ = self.cells(source, load, each[0])
                moved = 0
                for piece in (16, 8, 4):
                    while width * size - moved >= piece:
                        skip = self.const(moved // size, I64)
                        ends = (
                            b.ptr_add(ptr, self.arith(Arith.ADD, self.index(where), skip))
                            for ptr, where in ((target.ptr, to), (source.ptr, at))
                        )
                        nbytes = self.const(piece, I32)
                        b.emit(ops.Intrinsic("nv.cp_async", (*ends, nbytes, nbytes)))
                        moved += piece
                return ()

            def single() -> tuple[Value, ...]:
                for coords in each:
                    where, inside = self.cells(target, op, coords)
                    stored, valid = self.stored(op, self.element(op.value, coords))
                    with self.when(self.conjoin(valid, *inside)):
                        b.store(target.ptr, where, stored)
                return ()

            with self.when(self.first_copy(dist)):
                self.choose(whole, copies, single, ())

        self.by_runs(runs, self.conjoin(self.whole_tile(op, tile, width), self.whole_tile(load, tile, width)), run, 1)

    def whole_tile(self, op: ops.TileLoad | ops.TileStore, tile: TileType, width: int) -> Value | None:
        """Whether every run of `width` along the last axis of the tile of `op` can move as one vector.

        It can with its first and its last element inside the tensor, its last axis of stride 1, and `width` dividing
        its first element and the stride of every other axis it steps along, so each run starts on a multiple of it."""
        made = self.plan.made(op.view)
        axes = [axis for axis, squeezed in enumerate(op.squeezed) if not squeezed]
        first, inside = self.cells(made, op, tuple(self.const(0, INDEX) for _ in tile.shape))
        _, end = self.cells(made, op, tuple(self.const(extent - 1, INDEX) for extent in tile.shape))
        last = self.index(made.strides[axes[-1]])
        unit = (
            None if self.known.get(made.strides[axes[-1]].id) == 1 else self.arith(Arith.EQ, last, self.const(1, I64))
        )
        rows = [self.multiple(self.index(made.strides[axis]), width) for axis in axes[:-1]]
        return self.conjoin(unit, self.starts_aligned(first, inside, width), *rows, *inside, *end)

    def holds_under(self, op: ops.TileLoad, limit: int) -> Value:
        """Whether the tensor that `op` reads holds fewer than `limit` bytes."""
        first, *others = (self.index(extent) for extent in self.plan.made(op.view).extents)
        count = reduce(partial(self.arith, Arith.MUL), others, first)
        return self.arith(Arith.LT, count, self.const(limit * 8 // element(op.results[0].type).bits, I64))

    def multiple(self, number: Value, width: int) -> Value:
        """Whether the integer `number` is a multiple of `width`, in its own type."""
        modulus = self.arith(Arith.MOD, number, self.const(width, number.type))
        return self.arith(Arith.EQ, modulus, self.const(0, number.type))

    def starts_aligned(self, first: Value, inside: list[Value], width: int) -> Value:
        """Whether the element at index `first` lies on a multiple of `width`, read only where `inside` holds: outside
        the tensor an index marked as never wrapping may be poison, which a branch must not read and a select whose
        condition is false does not pass on."""
        aligned = self.multiple(first, width)
        held = self.conjoin(*inside)
        return aligned if held is None else self.builder.select(held, aligned, self.const(False, U1))

    def choose(
        self,
        cond: Value | None,
        then: Callable[[], tuple[Value, ...]],
        orelse: Callable[[], tuple[Value, ...]],
        types: tuple[Dtype, ...],
    ) -> tuple[Value, ...]:
        """`then()` where `cond` holds and `orelse()` elsewhere, each making values of `types`; with no condition, only
        `then()` is made."""
        if cond is None:
            return then()
        with self.builder.if_(cond, types) as branch:
            with branch.then(), self.scope():
                branch.yield_(*then())
            with branch.orelse(), self.scope():
                branch.yield_(*orelse())
        return branch.results

    def whole_run(self, op: ops.TileLoad | ops.TileStore, each: list[tuple[Value, ...]]) -> Value | None:
        """Whether the run of `op` over `each` can move as one vector: both ends inside the tensor, its last axis of
        stride 1, and its first element at a multiple of the width (the tensor itself starts on one)."""
        made = self.plan.made(op.view)
        axis = max(a for a, squeezed in enumerate(op.squeezed) if not squeezed)
        first, inside = self.cells(made, op, each[0])
        _, end = self.cells(made, op, each[-1])
        stride = self.index(made.strides[axis])
        unit = None if self.known.get(made.strides[axis].id) == 1 else self.arith(Arith.EQ, stride, self.const(1, I64))
        return self.conjoin(unit, self.starts_aligned(first, inside, len(each)), *inside, *end)

    def preload(self, load: ops.TileLoad, each: list[tuple[Value, ...]], whole: Value | None) -> None:
        """The elements of `load` along a run: one vector load where the run is whole, else one guarded load each. The
        cells of the single loads are worked out in their own branch, so a whole run pays for the two ends only. With
        no `whole` the run's tile was checked, and every element is valid with no mark of its own."""
        b, made = self.builder, self.plan.made(load.view)
        dtype = element(made.ptr.type)
        zero = self.const(0.0 if dtype.is_float else 0, dtype)
        first, inside = self.cells(made, load, each[0])
        bounded = bool(inside) and whole is not None
        count = len(each)

        def vector() -> tuple[Value, ...]:
            loaded = b.load(made.ptr, first, count, align=self.plan.aligned(made.ptr, count))
            return (*(b.extract(loaded, k) for k in range(count)), *([self.true()] * count if bounded else []))

        def single() -> tuple[Value, ...]:
            wheres = [self.cells(made, load, coords) for coords in each]
            valids = [self.conjoin(*inside) for _, inside in wheres]
            values = tuple(
                self.guarded(valid, lambda where=where: b.load(made.ptr, where), zero)
                if valid is not None
                else b.load(made.ptr, where)
                for (where, _), valid in zip(wheres, valids, strict=True)
            )
            return (*values, *(v for v in valids if v is not None))

        found = self.choose(whole, vector, single, (dtype,) * count + (U1,) * count * bounded)
        valids = iter(found[count:])
        for coords, loaded in zip(each, found[:count], strict=True):
            self.loads[-1][self.load_key(load, coords)] = Element(loaded, next(valids) if bounded else None)

    def visit_For(self, op: ops.For) -> None:
        carries = tuple(self.plan.carries[op.body.args[1 + i].id] for i, v in enumerate(op.inits) if _is_tile(v))
        if not carries:
            self.carriers.append(None)
            self.copy(op)
            self.carriers.pop()
            return
        with self.builder.at(op.span):
            for carry in carries:
                self.keep(carry, op)
            self.write_homes([(carry.arg, carry.init) for carry in carries])
        scalars = [i for i, v in enumerate(op.inits) if not _is_tile(v)]
        args = (op.body.args[0], *(op.body.args[1 + i] for i in scalars))
        self.carriers.append(carries)
        body = self.rewrite_region(op.body, args)
        self.carriers.pop()
        self.builder.emit(
            replace(
                op,
                start=self.lookup(op.start),
                stop=self.lookup(op.stop),
                step=self.lookup(op.step),
                inits=tuple(self.lookup(op.inits[i]) for i in scalars),
                body=body,
                results=tuple(op.results[i] for i in scalars),
            )
        )
        for carry in carries:
            self.homes[carry.result.id] = self.homes[carry.arg.id]

    def visit_If(self, op: ops.If) -> None:
        if any(_is_tile(v) for v in op.results):
            raise Refusal("if", "a branch that yields a tile is not lowered yet", op.span)
        self.carriers.append(None)
        self.copy(op)
        self.carriers.pop()

    def visit_Yield(self, op: ops.Yield) -> None:
        carries = self.carriers[-1] if self.carriers else None
        if carries:
            with self.builder.at(op.span):
                self.write_homes([(carry.arg, carry.yielded) for carry in carries])
            op = replace(op, values=tuple(v for v in op.values if not _is_tile(v)))
        self.builder.emit(op.map_operands(self.lookup))

    def define(self, op: Op, value: Value) -> None:
        verdict = self.plan.verdicts[value.id]
        if verdict.fused and len(verdict.roots) > 1 and isinstance(op, (*ELEMENTWISE, ops.Broadcast)):
            self.notes.append(
                Decision(
                    "tiles",
                    f"{op.head} recomputed",
                    f"read by {len(verdict.roots)} loops, recomputed: {self.plan.cost(value)} operations against a "
                    "stage and a barrier",
                    op.span,
                )
            )
        if verdict.fused or not verdict.roots:
            return
        with self.builder.at(op.span):
            self.keep_value(op, value, verdict)

    def keep_value(self, op: Op, value: Value, verdict: Verdict) -> None:
        assert verdict.home is not None, "a value that is kept has a home"
        what = {
            "registers": self.in_registers,
            "table": self.in_table,
            "shared": self.in_shared,
            "rows": self.in_rows,
            "scan": self.in_scan,
        }[verdict.home]
        what(op, value, verdict)
        if verdict.fence and value.id not in self.plan.local:
            self.builder.barrier(BarrierScope.BLOCK)
        along = f", read along its tensor's axis order {list(verdict.order)}" if verdict.order else ""
        self.note(op, f"{op.head} kept in {verdict.home}{along}", self.plan.dist(value))

    def keep(self, carry: Carry, op: ops.For) -> None:
        """Hold the next iteration in registers. Publish an addressable copy when other lanes or coordinates read it.

        The registers are the initial value's own when the loop is its last reader: a product's accumulator, carried
        through the step loop and the depth loop inside it, was otherwise copied in and back at every step."""
        tile = _tile(carry.arg)
        dist = self.plan.dist(carry.arg)
        invalid = self.plan.invalid[carry.arg.id]
        registers = self.homes.get(carry.init.id)
        if not (
            isinstance(registers, Registers)
            and registers.dist == dist
            and (registers.valids is not None) == invalid
            and self.plan.lends(carry.init, op)
        ):
            valids = self.local(U1, dist.registers) if invalid else None
            registers = Registers(self.local(tile.dtype, dist.registers), valids, dist)
        valids = registers.valids
        self.carry_registers[carry.arg.id] = registers
        if all(in_place for _, in_place, _, _ in map(self.plan.reads, (carry.arg, carry.result))):
            self.homes[carry.arg.id] = registers
            return
        private = dist.lanes == 1
        allocate = self.local if private else self.stage
        storage = Table if private else Shared
        self.homes[carry.arg.id] = storage(
            allocate(tile.dtype, dist.elements), allocate(U1, dist.elements) if valids is not None else None, tile.shape
        )
        handoff = "private table" if private else "block-shared memory with a barrier before and after publication"
        self.note(op, f"loop-carried tile {list(tile.shape)} read at other coordinates through {handoff}", dist)

    def in_registers(self, op: Op, value: Value, verdict: Verdict) -> None:
        tile = _tile(value)
        dist = self.plan.dist(value)
        home = Registers(
            self.local(tile.dtype, dist.registers),
            self.local(U1, dist.registers) if verdict.invalid else None,
            dist,
        )

        def write(frame: Frame) -> None:
            held = self.compute(op, frame.coords)
            self.builder.store(home.values, frame.register, held.value)
            if home.valids is not None:
                self.builder.store(home.valids, frame.register, held.valid or self.true())

        if dist.run > 1 and (loads := self.plan.run_loads(value)):
            self.runs(dist, loads, lambda frames: [self.framed(frame, write) for frame in frames])
        else:
            self.elements(dist, write)
        self.homes[value.id] = home

    def in_shared(self, op: Op, value: Value, verdict: Verdict) -> None:
        """The tile of `value` in block-shared memory.

        A load of a transposed tensor is written along the tensor's own order, so that lanes read neighbouring elements
        of memory. Where a reader crosses the rows (that load, a transpose, a gather), each row of the stage is one bank
        word longer, so that the lanes that read it along another axis meet different banks."""
        tile = _tile(value)
        dist = replace(self.plan.dist(value), order=verdict.order)
        home = self._stage_of(tile, dist, verdict)
        self.builder.barrier(BarrierScope.BLOCK)

        self.fill_stage(home, dist, self.plan.run_loads(value), lambda frame: self.compute(op, frame.coords))
        self.builder.barrier(BarrierScope.BLOCK)
        self.homes[value.id] = home

    def fill_stage(
        self, home: Shared, dist: Distribution, loads: tuple[ops.TileLoad, ...], made: Callable[[Frame], Element]
    ) -> None:
        """Write the element `made` of each frame of `dist` into `home`, a run of valid ones as one vector.

        loads: the loads of global tensors that the elements read, which move as vectors with them."""
        builder = self.builder

        def write(frame: Frame, held: Element) -> None:
            crossed = home.pad or home.order not in self._plain_orders(home)
            where = (
                self.ravel(frame.coords, home.shape, home.order, home.pad)
                if crossed
                else self.position(dist, frame.register)
            )
            with self.when(self.first_copy(dist)):
                builder.store(home.values, where, held.value)
                if home.valids is not None:
                    builder.store(home.valids, where, held.valid or self.true())

        def write_run(frames: Sequence[Frame]) -> None:
            held = [self.framed(frame, made) for frame in frames]
            if any(each.valid is not None for each in held) or not self.is_run(home, frames[0].coords):
                for frame, each in zip(frames, held, strict=True):
                    write(frame, each)
                return
            first, packed = self.position(dist, frames[0].register), builder.pack([each.value for each in held])
            builder.emit(ops.Store(home.values, first, packed, attrs=(("align", self._run_bytes(home)),)))

        if dist.run > 1:
            self.runs(dist, loads, write_run)
        else:
            self.elements(dist, lambda frame: write(frame, made(frame)))

    def _stage_of(self, tile: TileType, dist: Distribution, verdict: Verdict) -> Shared:
        """The block-shared stage of a tile: one a reader crosses the rows of has rows one bank word longer."""
        crossed = bool(verdict.order) or (verdict.gather and sum(extent > 1 for extent in tile.shape) > 1)
        pad = max(1, BANK_BYTES // max(tile.dtype.storage_bytes, 1)) if crossed else 0
        last = verdict.order[-1] if verdict.order else len(tile.shape) - 1
        count = dist.elements + pad * (dist.elements // tile.shape[last])
        valids = self.stage(U1, count) if verdict.invalid and verdict.bound is None else None
        return Shared(self.stage(tile.dtype, count), valids, tile.shape, verdict.order, pad, verdict.bound)

    def in_rows(self, op: Op, value: Value, verdict: Verdict) -> None:
        """The outputs of a reduction shared out over its workers, a row at a time each, then published through shared
        memory: a tall tile of short rows costs each thread its share of the rows, not all of them."""
        assert isinstance(op, ops.TileReduce)
        b, tile = self.builder, _tile(value)
        count, lanes = prod(tile.shape), self.plan.fold_lanes(op)
        workers = self.threads // lanes
        home = Shared(self.stage(tile.dtype, count), self.stage(U1, count) if verdict.invalid else None, tile.shape)
        worker = self.arith(Arith.DIV, self.thread(), self.const(lanes, INDEX))
        leader = None if lanes == 1 else self.arith(Arith.EQ, self.lane(lanes), self.const(0, INDEX))
        b.barrier(BarrierScope.BLOCK)

        def row(round_: Value) -> None:
            q = self.arith(Arith.ADD, self.arith(Arith.MUL, round_, self.const(workers, INDEX)), worker)
            inside = self.arith(Arith.LT, q, self.const(count, INDEX))
            clamped = b.select(inside, q, self.const(count - 1, INDEX))
            coords = self.unravel(clamped, tile.shape)
            total = self.fold(op, coords, clamped)
            with self.when(self.conjoin(inside, leader)):
                b.store(home.values, q, total)
                if home.valids is not None:
                    b.store(home.valids, q, self.logical_valid(op, coords) or self.true())

        self.serial(-(-count // workers), row)
        b.barrier(BarrierScope.BLOCK)
        self.homes[value.id] = home

    def in_scan(self, op: Op, value: Value, verdict: Verdict) -> None:
        """A scan along an axis: the operand is staged in block-shared memory with the scanned axis last (an invalid
        lane as the neutral element), `scan_rows` scans each row in place, and the result is read from the buffer. A
        tile that one thread holds takes memory of its own and no barrier."""
        assert isinstance(op, ops.TileScan)
        b, tile, source = self.builder, _tile(value), _tile(op.x)
        alone, machine = id(op) in self.plan.local_ops, self.plan.machine
        allocate = self.local if alone else self.stage
        if source.dtype != tile.dtype:
            raise Refusal("tile.scan", f"it scans {source.dtype} into {tile.dtype}", op.span)
        folded = accumulator(tile.dtype, op.op)
        cols = tile.shape[op.axis]
        rows = prod(tile.shape) // cols
        order = (*(a for a in range(len(tile.shape)) if a != op.axis), op.axis)
        dist = self.plan.dist(op.x, op)
        home = Shared(
            allocate(folded, rows * cols),
            allocate(U1, rows * cols) if verdict.invalid and verdict.bound is None else None,
            tile.shape,
            order,
            bound=verdict.bound,
        )
        neutral = identity(b, op.op, folded)

        def fence() -> None:
            if not alone:
                b.barrier(BarrierScope.BLOCK)

        fence()

        def made(frame: Frame) -> Element:
            held = self.element(op.x, frame.coords)
            widened = self.cast(held.value, folded)
            return Element(widened if held.valid is None else b.select(held.valid, widened, neutral), held.valid)

        self.fill_stage(home, dist, self.plan.run_loads(op.x), made)
        fence()
        scan_rows(
            b,
            replace(machine, threads=1) if alone else machine,
            op.op,
            home.values,
            rows,
            cols,
            exclusive=op.exclusive,
            reverse=op.reverse,
            neutral=neutral,
        )
        fence()
        self.homes[value.id] = home

    def in_table(self, op: Op, value: Value, verdict: Verdict) -> None:
        tile = _tile(value)
        count = prod(tile.shape)
        valids = self.local(U1, count) if verdict.invalid and verdict.bound is None else None
        home = Table(self.local(tile.dtype, count), valids, tile.shape, verdict.bound)
        if isinstance(op, ops.TileReduce):
            self.table_reduce(op, home)
        else:
            self.serial(count, lambda q: self.fill_table(op, home, q))
        self.homes[value.id] = home

    def fill_table(self, op: Op, home: Table, q: Value) -> None:
        held = self.compute(op, self.unravel(q, home.shape))
        self.builder.store(home.values, q, held.value)
        if home.valids is not None:
            self.builder.store(home.valids, q, held.valid or self.true())

    def write_homes(self, pairs: list[tuple[Value, Value]]) -> None:
        """Stage the next values in lane registers. Finish reading the old generation before publishing shared tiles.

        The widest tiles come first: a row of one reads the one value that its lane carries beside it."""
        groups: dict[Distribution, list[tuple[Registers, Value, Value]]] = {}
        for target, source in pairs:
            home = self.carry_registers[target.id]
            if self.homes.get(source.id) is not home:
                groups.setdefault(home.dist, []).append((home, target, source))
        for dist, group in sorted(groups.items(), key=lambda each: -each[0].registers):

            def write(frame: Frame, group: list[tuple[Registers, Value, Value]] = group) -> None:
                held = [self.element(source, frame.coords) for _, _, source in group]
                for (home, target, _), new in zip(group, held, strict=True):
                    self.builder.store(home.values, frame.register, new.value)
                    if home.valids is not None and not self.unchanged(target, home, frame, new):
                        self.builder.store(home.valids, frame.register, new.valid or self.true())

            self.elements(dist, write)

        published = [(self.homes[target.id], self.carry_registers[target.id]) for target, _ in pairs]
        shared = any(isinstance(home, Shared) for home, _ in published)
        if shared:
            self.builder.barrier(BarrierScope.BLOCK)
        for home, staged in published:
            if isinstance(home, Table | Shared):
                self.publish_carry(home, staged)
        if shared:
            self.builder.barrier(BarrierScope.BLOCK)

    def publish_carry(self, home: Table | Shared, staged: Registers) -> None:
        def write(frame: Frame) -> None:
            index = self.position(staged.dist, frame.register)
            with self.when(self.first_copy(staged.dist) if isinstance(home, Shared) else None):
                self.builder.store(home.values, index, self.builder.load(staged.values, frame.register))
                if home.valids is not None and staged.valids is not None:
                    self.builder.store(home.valids, index, self.builder.load(staged.valids, frame.register))

        self.elements(staged.dist, write)

    def element(self, value: Value, coords: tuple[Value, ...]) -> Element:
        """The element of `value` at `coords`, computed once in the loop being built."""
        if not _is_tile(value):
            return Element(self.lookup(value))
        if (found := self.memoized(value, coords)) is not None:
            return found
        key = (value.id, tuple(c.id for c in coords))
        home = self.homes.get(value.id)
        found = (
            self.read(home, value, coords)
            if home is not None
            else self.compute(self.plan.producer[value.id].op, coords)
        )
        self.memo[-1][key] = found
        return found

    def memoized(self, value: Value, coords: tuple[Value, ...]) -> Element | None:
        """The element of `value` at `coords` that the loop being built already computed or read, else None."""
        key = (value.id, tuple(c.id for c in coords))
        return next((scope[key] for scope in reversed(self.memo) if key in scope), None)

    def unchanged(self, target: Value, home: Registers, frame: Frame, new: Element) -> bool:
        """Whether `new`'s validity is the one this frame read from `home`, where `target` lives: storing it back is a
        byte read and written per element, which keeps a CPU's loop from vectorizing."""
        old = self.memoized(target, frame.coords)
        return (
            self.homes.get(target.id) is home and old is not None and new.valid is not None and new.valid == old.valid
        )

    def read(self, home: Home, value: Value, coords: tuple[Value, ...]) -> Element:
        b = self.builder
        match home:
            case Registers(values=values, valids=valids, dist=dist):
                frame = self.frame
                if frame is None or frame.coords is not coords or frame.dist != dist:
                    raise Refusal("tile", f"{value} is held in registers and read at other coordinates", None)
                return Element(
                    b.load(values, frame.register), None if valids is None else b.load(valids, frame.register)
                )
            case Shared() if self.is_run(home, coords):
                return self.read_run(home, value)[self.near.index(coords)]
            case (
                Table(values=values, valids=valids, shape=shape, bound=bound)
                | Shared(values=values, valids=valids, shape=shape, bound=bound)
            ):
                order, pad = (home.order, home.pad) if isinstance(home, Shared) else ((), 0)
                where = self.ravel(coords, shape, order, pad)
                held = self.cast(b.load(values, where), _tile(value).dtype)
                if valids is not None:
                    return Element(held, b.load(valids, where))
                if bound is None:
                    return Element(held)
                with b.at(bound.span):
                    return Element(held, self.conjoin(*self.cells(self.plan.made(bound.view), bound, coords)[1]))
        raise AssertionError(home)

    @contextmanager
    def nearby(self, each: Sequence[tuple[Value, ...]]) -> Generator[None]:
        """The elements at `each` as the run that a lane works on, one after another in its row."""
        saved, self.near = self.near, each
        yield
        self.near = saved

    @staticmethod
    def _plain_orders(home: Shared) -> tuple[tuple[int, ...], ...]:
        """The orders of the axes of `home` that lay its rows out one after another."""
        return (), tuple(range(len(home.shape)))

    def _run_bytes(self, home: Shared) -> int:
        """The bytes that the run at hand takes in `home`, as far as the start of a stage is aligned."""
        return min(len(self.near) * element(home.values.type).storage_bytes, SHARED_ALIGNMENT)

    def is_run(self, home: Shared, coords: tuple[Value, ...]) -> bool:
        """Whether the run at hand (`nearby`) holds `coords` and lies in `home` as one aligned vector."""
        pointer, count = home.values.type, len(self.near)
        assert isinstance(pointer, PtrType)
        return (
            count > 1
            and self.plan.machine.group_width > 1
            and pointer.space is Space.SHARED
            and home.valids is None
            and home.bound is None
            and not home.pad
            and home.order in self._plain_orders(home)
            and home.shape[-1] % count == 0
            and count <= count * pointer.dtype.storage_bytes <= self.wide_store_bytes
            and coords in self.near
            and all(each[:-1] == coords[:-1] for each in self.near)
        )

    def read_run(self, home: Shared, value: Value) -> list[Element]:
        """The elements of `value` along the run at hand, loaded from shared memory as one vector.

        Lanes that read runs of four an element at a time meet in 8 of an NVIDIA card's 32 banks, and wait four turns
        for each."""
        b, count = self.builder, len(self.near)
        loaded = b.load(home.values, self.ravel(self.near[0], home.shape), count, align=self._run_bytes(home))
        made = [Element(self.cast(b.extract(loaded, place), _tile(value).dtype)) for place in range(count)]
        for coords, held in zip(self.near, made, strict=True):
            self.memo[-1][value.id, tuple(c.id for c in coords)] = held
        return made

    @contextmanager
    def own_row(self, op: ops.Broadcast, coords: tuple[Value, ...], narrow: tuple[Value, ...]) -> Generator[None]:
        """The frame at `coords` as the one of the value a row of `op` repeats, where a lane holds the row."""
        saved = self.frame
        if saved is not None and saved.coords is coords and {op.x.id, op.results[0].id} <= self.plan.rowwise:
            row = self.arith(Arith.DIV, saved.register, self.const(_tile(op.results[0]).shape[-1], INDEX))
            self.frame = Frame(self.plan.dist(op.x), row, narrow)
        yield
        self.frame = saved

    def compute(self, op: Op, coords: tuple[Value, ...]) -> Element:
        with self.builder.at(op.span):
            match op:
                case ops.Fill(value=scalar):
                    return Element(self.typed(self.lookup(scalar), element(op.results[0].type)))
                case ops.Arange(axis=axis, start=start):
                    dtype = element(op.results[0].type)
                    index = self.cast(coords[axis], dtype)
                    return Element(index if start is None else self.arith(Arith.ADD, self.typed(start, dtype), index))
                case ops.TileLoad():
                    return self.shared_load(op, coords)
                case ops.Transpose(x=x, perm=perm):
                    inverse = [0] * len(perm)
                    for axis, source in enumerate(perm):
                        inverse[source] = axis
                    return self.element(x, tuple(coords[a] for a in inverse))
                case ops.Repeat(x=x, factors=factors):
                    return self.element(
                        x,
                        tuple(
                            c if f == 1 else self.arith(Arith.DIV, c, self.const(f, INDEX))
                            for c, f in zip(coords, factors, strict=True)
                        ),
                    )
                case ops.Flip(x=x, axis=axis):
                    last = self.const(_tile(x).shape[axis] - 1, INDEX)
                    flipped = self.arith(Arith.SUB, last, coords[axis])
                    return self.element(x, (*coords[:axis], flipped, *coords[axis + 1 :]))
                case ops.Broadcast(x=x):
                    narrow = self.aligned(_tile(x).shape, _tile(op.results[0]).shape, coords)
                    with self.own_row(op, coords, narrow):
                        return self.element(x, narrow)
                case ops.Reshape(x=x):
                    return self.element(x, self.reshaped(coords, _tile(op.results[0]).shape, _tile(x).shape))
                case ops.Pad():
                    return self.padded(op, coords)
                case ops.Windows(x=x, block=block, step=step, dilation=dilation):
                    *lead, tap = coords
                    taps = self.unravel(tap, block)
                    return self.element(
                        x, tuple(self.stepped(*parts) for parts in zip(lead, step, taps, dilation, strict=True))
                    )
                case ops.TileReduce():
                    assert self.frame is not None, "a reduction is computed in the loop over the rows a lane holds"
                    total = self.fold(op, coords, self.frame.register)
                    return Element(total, self.logical_valid(op, coords))
            if isinstance(op, ELEMENTWISE):
                return self.elementwise(op, coords)
        raise Refusal(op.head, "the tiles pass cannot compute an element of it", op.span)

    def stepped(self, window: Value, step: int, tap: Value, dilation: int) -> Value:
        """The coordinate of tap `tap` of window `window`: `window * step + tap * dilation`."""
        return self.arith(
            Arith.ADD,
            self.arith(Arith.MUL, window, self.const(step, INDEX)),
            self.arith(Arith.MUL, tap, self.const(dilation, INDEX)),
        )

    def padded(self, op: ops.Pad, coords: tuple[Value, ...]) -> Element:
        """The element of a padded tile: the operand's where it holds one, else the fill, so no lane is invalid."""
        filler = self.typed(self.lookup(op.fill), element(op.results[0].type))

        def held(inner: tuple[Value, ...]) -> Value:
            found = self.element(op.x, inner)
            return found.value if found.valid is None else self.builder.select(found.valid, found.value, filler)

        if not any(op.before) and not any(op.after):
            return Element(held(coords))
        grown = list(zip(coords, op.before, op.after, _tile(op.x).shape, strict=True))
        inner = tuple(self.arith(Arith.SUB, c, self.const(before, INDEX)) for c, before, _, _ in grown)
        within = self.conjoin(
            *(self.arith(Arith.GE, c, self.const(before, INDEX)) for c, before, _, _ in grown if before),
            *(
                self.arith(Arith.LT, c, self.const(before + extent, INDEX))
                for c, before, after, extent in grown
                if after
            ),
        )
        return Element(held(inner) if within is None else self.guarded(within, lambda: held(inner), filler))

    def reshaped(self, coords: tuple[Value, ...], shape: tuple[int, ...], source: tuple[int, ...]) -> tuple[Value, ...]:
        """The coordinates, in a tile of shape `source`, of the element at `coords` of its reshape to `shape`: the same
        row-major position, which shapes that differ only in axes of extent 1 share coordinate by coordinate."""
        if [extent for extent in shape if extent != 1] == [extent for extent in source if extent != 1]:
            kept = (c for c, extent in zip(coords, shape, strict=True) if extent != 1)
            return tuple(self.const(0, INDEX) if extent == 1 else next(kept) for extent in source)
        return self.unravel(self.ravel(coords, shape), source)

    def elementwise(self, op: Op, coords: tuple[Value, ...]) -> Element:
        """The operation over the elements of its tile operands at `coords`: a scalar operand stays as it is, an
        operand of fewer axes is read at the coordinates it shares, and an axis of extent 1 is read at 0."""
        result = _tile(op.results[0])
        dtype = result.dtype
        held: dict[int, Element] = {}
        for operand in op.operands():
            if _is_tile(operand) and operand.id not in held:
                held[operand.id] = self.element(operand, self.aligned(_tile(operand).shape, result.shape, coords))
        target = self.target_dtype(op, dtype)

        def scalar(operand: Value) -> Value:
            if operand.id in held:
                return held[operand.id].value
            value = self.lookup(operand)
            return self.typed(value, target) if element(value.type).is_py else value

        new = self.builder.value(dtype)
        self.builder.emit(replace(op.map_operands(scalar), results=(new,), span=op.span))
        return Element(new, self.conjoin(*(e.valid for e in held.values())))

    def target_dtype(self, op: Op, result: Dtype) -> Dtype:
        """The dtype a Python number among the operands of `op` takes: the other operand's for a comparison, else the
        result's."""
        if isinstance(op, ops.Binary) and op.op in ops.PREDICATES:
            for operand in op.operands():
                if not element(operand.type).is_py:
                    return element(operand.type)
        return result

    def aligned(self, shape: tuple[int, ...], whole: tuple[int, ...], coords: tuple[Value, ...]) -> tuple[Value, ...]:
        """The coordinates that read a tile of `shape` inside an expression of shape `whole`: operands align on their
        last axes, and an axis of extent 1 broadcasts."""
        if shape == whole:
            return coords
        picked = coords[len(whole) - len(shape) :]
        return tuple(self.const(0, INDEX) if extent == 1 else c for extent, c in zip(shape, picked, strict=True))

    def load_key(self, op: ops.TileLoad, coords: tuple[Value, ...]) -> tuple:
        """What names a load of one window at one element, however many loads of the source read it."""
        canon = self.plan.canon
        return (
            canon(op.view),
            tuple(canon(v) for v in op.starts),
            op.extents,
            op.squeezed,
            tuple(None if v is None else canon(v) for v in op.bounds),
            tuple(c.id for c in coords),
        )

    def shared_load(self, op: ops.TileLoad, coords: tuple[Value, ...]) -> Element:
        """The load of `op`, made once in a loop for each window and element however many tiles read it."""
        key = self.load_key(op, coords)
        for scope in reversed(self.loads):
            if key in scope:
                return scope[key]
        found = self.loads[-1][key] = self.load(op, coords)
        return found

    def load(self, op: ops.TileLoad, coords: tuple[Value, ...]) -> Element:
        made = self.plan.made(op.view)
        where, inside = self.cells(made, op, coords)
        dtype = element(op.results[0].type)
        valid = self.conjoin(*inside)
        if valid is None:
            return Element(self.builder.load(made.ptr, where))
        zero = self.const(0.0 if dtype.is_float else 0, dtype)
        return Element(self.guarded(valid, lambda: self.builder.load(made.ptr, where), zero), valid)

    def cells(
        self,
        made: ops.MakeView,
        op: ops.TileLoad | ops.TileStore,
        coords: tuple[Value, ...],
        skip: Collection[int] = (),
    ) -> tuple[Value, list[Value]]:
        """The element's linear index at `coords`, and what keeps it inside on every axis but `skip`.

        Each cell lies below its extent, and below the stop of a bounded slice. The squeezed axes, which no coordinate
        moves, come first in both, so every element of the tile shares one value for their part and adds only its own.
        The index is 32 bits wide in a narrow tensor whose slices start inside it or, as they stop, at 32-bit values.
        Its sums and products are marked as never wrapping, so the backend may widen them into one pointer step a loop
        trip: a lane inside the tensor never wraps, and one outside it reaches only an access that never runs.
        With 64 bits a running sum of 4,096 rows took an RTX 5080 2.6 ms where 1.9 do. A place that a loop counts keeps
        its own width: products of a row with 200 others took it 439 us with 32 bits and 237 with 64 (2026-12-26)."""
        ends = [stop for stop in op.bounds if stop is not None]
        ends += [
            start
            for axis, start in enumerate(op.starts)
            if start.id in self.plan.below or not self.plan.is_inside(made, axis, start, 1)
        ]
        narrow = made.ptr.id in self.plan.narrow and all(map(self.fits32, ends))
        width = I32 if narrow else I64
        moving = iter(coords)
        offsets = [None if squeezed else self.cast(next(moving), width) for squeezed in op.squeezed]
        where = self.index(made.offset, width)
        inside: list[Value] = []
        for axis in sorted(range(len(offsets)), key=lambda axis: offsets[axis] is not None):
            start, cell = op.starts[axis], self.index(op.starts[axis], width)
            if (offset := offsets[axis]) is not None:
                top = self.plan.bound(start) if narrow else None
                cell = self.arith(Arith.ADD, cell, offset, no_wrap=top is not None and top + op.extents[axis] <= 2**31)
            if axis not in skip and not self.plan.is_inside(
                made, axis, start, 1 if offset is None else op.extents[axis]
            ):
                inside.append(self.arith(Arith.LT, cell, self.index(made.extents[axis], width)))
                if not self.plan.nonnegative(start):
                    inside.append(self.arith(Arith.GE, cell, self.const(0, width)))
            if axis not in skip and (stop := op.bounds[axis]) is not None:
                inside.append(self.arith(Arith.LT, cell, self.index(stop, width)))
            step = self.arith(Arith.MUL, cell, self.index(made.strides[axis], width), no_wrap=narrow)
            where = self.arith(Arith.ADD, where, step, no_wrap=narrow)
        return where, inside

    def fits32(self, value: Value) -> bool:
        """Whether `value` is a signed 32-bit integer without a change of value, with room for a tile's extent above it:
        a known one in range, a signed one of 32 bits or an integer of fewer, or a never-negative one whose `bound`
        lies below 2**30."""
        if isinstance(number := self.known.get(value.id), int):
            return -(2**31) <= number < 2**31
        if not (isinstance(kind := value.type, Dtype) and kind.is_int):
            return False
        if kind.bits < 32 or (kind.bits == 32 and kind.kind is Kind.SINT):
            return True
        return self.plan.nonnegative(value) and (top := self.plan.bound(value)) is not None and top < 2**30

    def table_reduce(self, op: ops.TileReduce, home: Table) -> None:
        out = home.shape

        def row(q: Value) -> None:
            coords = self.unravel(q, out)
            self.builder.store(home.values, q, self.fold(op, coords, q))
            if home.valids is not None:
                self.builder.store(home.valids, q, self.logical_valid(op, coords) or self.true())

        self.serial(prod(out), row)

    def logical_valid(self, op: ops.TileReduce, out: tuple[Value, ...]) -> Value | None:
        """Whether the output element at `out` is a row of the tensor."""
        first = self.const(0, INDEX)
        coords = tuple(first if slot is None else slot for slot in _slots(op, out))
        return self.row_valid(op.x, coords, op.axes)

    def row_valid(self, value: Value, coords: tuple[Value, ...], axes: tuple[int, ...]) -> Value | None:
        """The bounds of the loads under `value`, at `coords`, on every axis but `axes`, or None.

        A value kept in a home has the bounds of the loads it was computed from: a log softmax's line, held in registers
        because three loops read it, lost its rows' bounds and raised on the padded rows of a tile of 4 by 8."""
        site = self.plan.producer.get(value.id)
        if not _is_tile(value) or site is None:
            return None
        op = site.op
        with self.builder.at(op.span):
            match op:
                case ops.TileLoad():
                    kept = [a for a, squeezed in enumerate(op.squeezed) if not squeezed]
                    folded = [kept[axis] for axis in axes]
                    return self.conjoin(*self.cells(self.plan.made(op.view), op, coords, folded)[1])
                case ops.Transpose(x=x, perm=perm):
                    moved = list(coords)
                    for position, source in enumerate(perm):
                        moved[source] = coords[position]
                    return self.row_valid(x, tuple(moved), tuple(perm[axis] for axis in axes))
                case ops.Flip(x=x, axis=flipped):
                    last = self.const(_tile(x).shape[flipped] - 1, INDEX)
                    turned = tuple(self.arith(Arith.SUB, last, c) if a == flipped else c for a, c in enumerate(coords))
                    return self.row_valid(x, turned, axes)
                case ops.Repeat(x=x, factors=factors):
                    divided = tuple(
                        c if f == 1 else self.arith(Arith.DIV, c, self.const(f, INDEX))
                        for c, f in zip(coords, factors, strict=True)
                    )
                    return self.row_valid(x, divided, axes)
                case ops.Broadcast(x=x):
                    return self.row_valid(x, self.aligned(_tile(x).shape, _tile(value).shape, coords), axes)
                case ops.Windows(x=x, step=step) if axes == (len(coords) - 1,):
                    zero = self.const(0, INDEX)
                    first = tuple(self.stepped(c, s, zero, 1) for c, s in zip(coords[:-1], step, strict=True))
                    return self.element(x, first).valid
            if not isinstance(op, ELEMENTWISE):
                return None
            whole = _tile(value).shape
            found = []
            for operand in op.operands():
                if not _is_tile(operand):
                    continue
                shape = _tile(operand).shape
                lead, aligned = len(whole) - len(shape), self.aligned(shape, whole, coords)
                here = tuple(axis - lead for axis in axes if axis >= lead)
                found.append(self.row_valid(operand, aligned, here) if here else self.element(operand, aligned).valid)
            return self.conjoin(*found)

    def fold(self, op: ops.TileReduce, out: tuple[Value, ...], row: Value) -> Value:
        """The total of the output element at `out`."""
        b, tile = self.builder, _tile(op.x)
        reduced = tuple(tile.shape[axis] for axis in op.axes)
        extent = prod(reduced)
        tree = self.plan.tree(op)
        counting = op.op is CombineOp.COUNT
        combining = CombineOp.ADD if counting else op.op
        dtype = I32 if counting else accumulator(tile.dtype, op.op)
        if counting and (counted := self.counted(op, out)) is not None:
            return self.finished(op, out, counted, dtype)
        frame_dist = self.plan.dist(op.x, op)
        lanes = self.plan.fold_lanes(op)
        pin = self.plan.pin(op)
        held_here = self.plan.reads_in_place(op) and self.holds_registers(op.x)
        loads = () if counting or pin is not None or held_here else self.plan.vector_loads(op.x) or ()
        is_held_run = held_here and not counting and frame_dist.run > 1
        alone = self.walks_rows and not tree and len(loads) > 0 and dtype.is_float
        share = extent // lanes if tree else extent
        run = frame_dist.run if is_held_run else self.fold_run(op, loads, share, alone=alone)
        units = extent // run
        rounds = -(-units // lanes) if tree else units
        pairwise = not counting and dtype.is_float and 1 < rounds <= TREE_ROUNDS
        blocked = (
            not counting and dtype.is_float and combining in (CombineOp.ADD, CombineOp.MUL) and rounds > TREE_ROUNDS
        )
        totals = self.side_totals(loads, run, rounds) if alone and run > 1 and rounds > UNROLLED else 0
        width = min(rounds, TREE_ROUNDS)
        blocks = -(-rounds // width)
        grouped = blocked and self.plan.machine.group_width == 1 and blocks > TREE_ROUNDS
        joined = ("block" if lanes >= self.threads else "group") if tree else "no collective"
        sized = self.plan.machine.size_class(extent)
        where = f"size class {sized}"
        folding = (
            f"folded pairwise in blocks of {TREE_ROUNDS}, the blocks in index order"
            if blocked
            else "folded in index order"
        )
        if id(op) in self.plan.local_ops:
            where = "a tile one thread holds" + (
                "" if sized is SizeClass.THREAD else f", though its size class is {sized}: its items loop is not a grid"
            )
        order: Tree = Chain(count=rounds)
        if totals:
            folding = f"read in order, {totals} totals side by side for every {TREE_ROUNDS} rounds"
            side = Strides(lanes=totals, inner=Chain(count=-(-width // totals)), outer=Halving(count=totals))
            order = Blocks(size=width, inner=side, outer=Chain(count=blocks))
        elif pairwise:
            order = Halving(count=rounds)
        elif blocked:
            across: Tree = Chain(count=blocks)
            if grouped:
                groups = -(-blocks // TREE_ROUNDS)
                across = Blocks(size=TREE_ROUNDS, inner=Chain(count=TREE_ROUNDS), outer=Chain(count=groups))
                folding = f"folded pairwise in blocks of {width}, then in groups of {TREE_ROUNDS} block sums"
            order = Blocks(size=width, inner=Halving(count=width), outer=across)
        if tree:
            order = Strides(lanes=lanes, inner=order, outer=self.plan.machine.lane_tree(lanes))
        if run > 1:
            order = Blocks(size=run, inner=Halving(count=run), outer=order)
            where = f"{where}, read {run} consecutive elements an access"
        why = (
            f"extent {extent} is {where}: {lanes} lanes, {rounds} rounds each, "
            f"{'folded pairwise as the lane tree does' if pairwise and not totals else folding}, "
            f"combined over {joined}"
        )
        if pin is not None:
            why = f"extent {extent} folded by one thread in the tree a replay pins, in place of this target's {order}"
        self.notes.append(Decision("tiles", _fold_name(op), why, op.span, tree=pin or order))
        lane = self.lane(lanes)
        slots = _slots(op, out)
        partial_round = tree and rounds * lanes != units

        def rounds_total(*, checked: bool) -> Value:
            """This lane's rounds folded in the order of the decision.

            A `checked` fold tests each run it reads as a vector for lying whole inside its tensors, which the other
            was told once for the tile."""

            def placed(index: Value, *, ends: bool) -> tuple[Value, Value | None]:
                """Where this lane reads at round `index`, and whether that lies in the extent where it may not."""
                k = index
                if tree:
                    k = self.arith(Arith.ADD, self.arith(Arith.MUL, index, self.const(lanes, INDEX)), lane)
                if not (partial_round and ends):
                    return k, None
                guard = self.arith(Arith.LT, k, self.const(units, INDEX))
                return b.select(guard, k, self.const(0, INDEX)), guard

            def contribution(
                index: Value, inside: Value | None = None, *, ends: bool = True
            ) -> tuple[Value, Value | None]:
                """The element this lane folds at round `index`, and whether it counts.

                A round past the last (`inside` false) reads the last round's element and does not count. `ends` says
                that `index` may be the last round, where some lanes may have nothing to read."""
                if inside is not None:
                    index = b.select(inside, index, self.const(rounds - 1, INDEX))
                position, guard = placed(index, ends=ends)
                if run > 1:
                    each = self.run_coords(position, run, reduced, slots)
                    self.preload_run(loads, each, checked=checked)
                    held_at = (frame_dist, index) if is_held_run else None
                    return self.fold_of_run(op, each, held_at), self.conjoin(inside, guard)
                where = iter(self.unravel(position, reduced))
                coords = tuple(next(where) if slot is None else slot for slot in slots)
                saved = self.frame
                if held_here:
                    register = self.arith(Arith.ADD, self.arith(Arith.MUL, row, self.const(rounds, INDEX)), index)
                    self.frame = Frame(frame_dist, register, coords)
                held = self.element(op.x, coords)
                self.frame = saved
                return held.value, self.conjoin(inside, guard, held.valid)

            def block(first: Value | None, held: int, *, last: bool) -> Value:
                """The `held` rounds from round `first` (the first round when None) folded in one balanced tree.

                Up to `UNROLLED` rounds fold at a time in registers, round `p` with the rounds a stride after it: the
                first levels of the tree, with one local store a step in place of one a round. A tree of fewer leaves
                than a power of two passes on the leaf whose partner is missing, so only the stride that crosses the
                end tests its rounds. A store a round made a sum of 32,000,000 values in chunks of 61 rounds 2.6 times
                slower than one in chunks of 64 on an M4 Pro (2026-12-22). `last` says that the block ends the fold."""
                neutral = identity(b, combining, dtype)
                groups = max(1, (1 << (held - 1).bit_length()) // UNROLLED)

                def join(left: Value, right: Value) -> Value:
                    return combine(b, combining, left, right)

                def leaf(step: Value, start: int) -> Value:
                    offset = self.arith(Arith.ADD, step, self.const(start, INDEX)) if start else step
                    index = offset if first is None else self.arith(Arith.ADD, first, offset)
                    crosses = start + groups > held
                    inside = self.arith(Arith.LT, offset, self.const(held, INDEX)) if crosses else None
                    value, valid = contribution(index, inside, ends=last and start + groups >= held)
                    widened = self.cast(value, dtype)
                    return widened if valid is None else b.select(valid, widened, neutral)

                partials = self.local(dtype, groups)
                with (
                    b.for_(Level.ELEMENTS, self.const(0, INDEX), self.const(groups, INDEX), name="j") as loop,
                    self.scope(),
                ):
                    strided = [leaf(loop.index, start) for start in range(0, held, groups)]
                    b.store(partials, loop.index, halving(strided, join))
                return halving([b.load(partials, self.const(i, INDEX)) for i in range(groups)], join)

            if pin is not None or totals:
                neutral = identity(b, combining, dtype)
                past = pin is not None and pin.leaves > extent

                def leaf(index: Value) -> Value:
                    inside = self.arith(Arith.LT, index, self.const(extent, INDEX)) if past else None
                    value, valid = contribution(index, inside)
                    widened = self.const(1, I32) if counting else self.cast(value, dtype)
                    return widened if valid is None else b.select(valid, widened, neutral)

                if pin is None:
                    return self.walk((rounds, totals), leaf, combining, dtype)
                return self.ordered(pin, leaf, combining, dtype)
            if pairwise or blocked:
                if blocks == 1:
                    return block(None, rounds, last=True)
                zero, whole = self.const(0, INDEX), (rounds - partial_round) // width

                def chain(start: Value, end: Value, leaf: Callable[[Value], Value]) -> Value:
                    with (
                        b.for_(Level.ELEMENTS, start, end, inits=(identity(b, combining, dtype),)) as loop,
                        self.scope(),
                    ):
                        loop.yield_(combine(b, combining, loop.carried[0], leaf(loop.index)))
                    return loop.results[0]

                def block_sum(i: Value) -> Value:
                    return block(self.arith(Arith.MUL, i, self.const(width, INDEX)), width, last=False)

                def group(g: Value) -> Value:
                    first = self.arith(Arith.MUL, g, self.const(TREE_ROUNDS, INDEX))
                    return chain(first, self.arith(Arith.ADD, first, self.const(TREE_ROUNDS, INDEX)), block_sum)

                def ended(total: Value) -> Value:
                    if whole == blocks:
                        return total
                    past = whole * width
                    return combine(b, combining, total, block(self.const(past, INDEX), rounds - past, last=True))

                if not grouped:
                    return ended(chain(zero, self.const(whole, INDEX), block_sum))
                full = whole // TREE_ROUNDS
                total = chain(zero, self.const(full, INDEX), group)
                if full * TREE_ROUNDS < blocks:
                    rest = (self.const(full * TREE_ROUNDS, INDEX), self.const(whole, INDEX))
                    last = chain(*rest, block_sum) if full * TREE_ROUNDS < whole else identity(b, combining, dtype)
                    total = combine(b, combining, total, ended(last))
                return total
            with (
                b.for_(
                    Level.ELEMENTS,
                    self.const(0, INDEX),
                    self.const(rounds, INDEX),
                    inits=(identity(b, combining, dtype),),
                    name="j",
                ) as loop,
                self.scope(),
            ):
                value, valid = contribution(loop.index)
                if counting:
                    one, none = self.const(1, I32), self.const(0, I32)
                    loop.yield_(
                        combine(b, combining, loop.carried[0], one if valid is None else b.select(valid, one, none))
                    )
                else:
                    grown = combine(b, combining, loop.carried[0], self.cast(value, dtype))
                    loop.yield_(grown if valid is None else b.select(valid, grown, loop.carried[0]))
            return loop.results[0]

        entire = None
        if run > 1 and not is_held_run:
            reads = tuple(dict.fromkeys(loads))
            limit = self.paced_bytes if tree else None
            small = () if limit is None else (self.holds_under(load, limit) for load in reads)
            entire = self.conjoin(*(self.whole_tile(load, tile, run) for load in reads), *small)
        if entire is None:
            total = rounds_total(checked=True)
        else:
            (total,) = self.choose(
                entire, lambda: (rounds_total(checked=False),), lambda: (rounds_total(checked=True),), (dtype,)
            )
        if tree:
            scope = CollectiveScope.BLOCK if lanes >= self.threads else CollectiveScope.GROUP
            partial, total = total, b.value(total.type)
            b.emit(ops.Reduce(combining, partial, scope, results=(total,), attrs=PINNED))
        return self.finished(op, out, total, dtype)

    def finished(self, op: ops.TileReduce, out: tuple[Value, ...], total: Value, dtype: Dtype) -> Value:
        """The folded `total` combined with the starting value of `op`, if any, as the type of its result."""
        if op.acc is not None:
            combining = CombineOp.ADD if op.op is CombineOp.COUNT else op.op
            start = self.cast(self.element(op.acc, out).value, dtype)
            total = combine(self.builder, combining, start, total)
        return self.cast(total, element(op.results[0].type))

    def counted(self, op: ops.TileReduce, out: tuple[Value, ...]) -> Value | None:
        """The valid elements a count folds along its one axis, read from the bounds of one load.

        None where another tile decides them. A mean of a loaded line divides by what the bounds leave of it, with no
        fold.

        An operand of extent 1 on that axis, such as a broadcast mean, adds only its row's validity, so each of a layer
        norm's three means counts from the bounds of the line it loaded (six of its twelve barriers were counts)."""
        tile = _tile(op.x)
        axis = op.axes[0]
        loads = self.bounding_loads(op.x, axis) if len(op.axes) == 1 else None
        if loads is None or len(loads) > 1 or any(_tile(load.results[0]).shape != tile.shape for load in loads):
            return None
        along = [[a for a, squeezed in enumerate(load.squeezed) if not squeezed][axis] for load in loads]
        if not all(self.plan.nonnegative(load.starts[a]) for load, a in zip(loads, along, strict=True)):
            return None
        extent, b = tile.shape[axis], self.builder
        coords = tuple(self.const(0, INDEX) if slot is None else slot for slot in _slots(op, out))
        self.notes.append(
            Decision(
                "tiles",
                _fold_name(op),
                f"extent {extent} counted from the bounds of its load: no fold",
                op.span,
            )
        )
        with b.at(op.span):
            rows, count = self.row_valid(op.x, coords, op.axes), self.const(extent, I32)
            for load, a in zip(loads, along, strict=True):
                made, start = self.plan.made(load.view), load.starts[a]
                rows = self.conjoin(rows, *self.cells(made, load, coords, (a,))[1])
                if load.bounds[a] is None and self.plan.is_inside(made, a, start, extent):
                    continue
                end = self.index(made.extents[a])
                if (stop := load.bounds[a]) is not None:
                    end = combine(b, CombineOp.MIN, end, self.index(stop))
                left = self.arith(Arith.SUB, end, self.index(start))
                within = combine(b, CombineOp.MIN, left, self.const(extent, I64))
                count = self.cast(combine(b, CombineOp.MAX, within, self.const(0, I64)), I32)
            return count if rows is None else b.select(rows, count, self.const(0, I32))

    def bounding_loads(self, value: Value, axis: int) -> list[ops.TileLoad] | None:
        """The loads whose bounds alone decide which elements of `value` are valid along `axis`: none where every one
        is, or where `value` has extent 1 there and so adds only its row's validity; None where another tile decides."""
        tile = _tile(value)
        if tile.shape[axis] == 1 or not self.plan.invalid.get(value.id, False):
            return []
        site = self.plan.producer.get(value.id)
        op = None if site is None else site.op
        if isinstance(op, ops.TileLoad):
            return [op]
        if isinstance(op, ops.Broadcast):
            operands = [op.x]
        elif isinstance(op, ELEMENTWISE):
            operands = [v for v in op.operands() if _is_tile(v)]
        else:
            return None
        found: list[ops.TileLoad] = []
        for operand in operands:
            here = axis - (len(tile.shape) - len(_tile(operand).shape))
            inner = [] if here < 0 else self.bounding_loads(operand, here)
            if inner is None:
                return None
            found += [load for load in inner if all(load is not seen for seen in found)]
        return found

    def fold_run(self, op: ops.TileReduce, loads: tuple[ops.TileLoad, ...], share: int, *, alone: bool) -> int:
        """The consecutive elements one access of a fold reads, 1 for one at a time.

        It is `access_run` where the fold computes each element from global tensors of whole-byte numbers and reduces
        along their last axis, which each load keeps (a line along an earlier axis strides through memory). Each thread
        folds `share` elements. One that folds a row `alone` reads at most `WALKED_VALUES`: 90,000 products of pairs of
        rows of 300 took an M4 Pro 86 us in halves so and 169 by 2, and 103 and 182 in singles. The lanes of a group
        that fold several tensors read at most `Target.pair_bytes` of each."""
        tile = _tile(op.x)
        dtypes = [element(self.plan.made(load.view).ptr.type) for load in loads]
        if (
            not loads
            or len(tile.shape) - 1 not in op.axes
            or any(d.sub_byte or d.part is not None or (d.is_int and d.bits < 8) for d in dtypes)
            or not all(load.squeezed[-1] is False for load in loads)
        ):
            return 1
        widest, most = max(d.storage_bytes for d in dtypes), self.plan.machine.target.pair_bytes
        run = self.access_run(tile.shape[-1], share, widest)
        if alone:
            return min(run, WALKED_VALUES)
        return min(run, max(1, most // widest)) if most and len(loads) > 1 else run

    def side_totals(self, loads: Collection[ops.TileLoad], run: int, rounds: int) -> int:
        """The totals a thread that folds a row alone grows side by side, a power of two that `rounds` fill.

        A trip then reads `WALKED_BYTES` of a row, so its loads wait for the memory together. The sums of 1,024 pairs of
        rows of 1,008 halves took an M5 Ultra 23 us with 4 totals, 16 with 8 and 12 with 16 (2026-12-24)."""
        widest = max(element(self.plan.made(load.view).ptr.type).storage_bytes for load in loads)
        return min(WALKED_TOTALS, WALKED_BYTES // (run * widest), 1 << rounds.bit_length() - 1)

    def run_coords(
        self, position: Value, run: int, reduced: tuple[int, ...], slots: Sequence[Value | None]
    ) -> list[tuple[Value, ...]]:
        """The coordinates of the `run` consecutive elements of run `position`.

        They run along the `reduced` axes, which are the empty `slots`."""
        first = self.arith(Arith.MUL, position, self.const(run, INDEX))
        each: list[tuple[Value, ...]] = []
        for step in range(run):
            at = self.arith(Arith.ADD, first, self.const(step, INDEX)) if step else first
            where = iter(self.unravel(at, reduced))
            each.append(tuple(next(where) if slot is None else slot for slot in slots))
        return each

    def preload_run(self, loads: tuple[ops.TileLoad, ...], each: list[tuple[Value, ...]], *, checked: bool) -> None:
        """Reads the elements `each` of every load, in one vector access where the run is whole.

        A run that is not `checked` is whole, since its tile is."""
        distinct = tuple(dict.fromkeys(loads))
        whole = self.conjoin(*(self.whole_run(load, each) for load in distinct)) if checked else None
        for load in distinct:
            self.preload(load, each, whole)

    def fold_of_run(
        self, op: ops.TileReduce, each: Sequence[tuple[Value, ...]], held_at: tuple[Distribution, Value] | None = None
    ) -> Value:
        """The elements `each` of a run joined in a balanced tree, one that is not valid as the identity.

        `held_at` names the distribution of the registers that hold the operand and this lane's round, whose run of
        registers is read in place."""
        b, combining = self.builder, op.op
        dtype = accumulator(_tile(op.x).dtype, combining)
        neutral = identity(b, combining, dtype)
        leaves = []
        with self.nearby(each):
            for step, coords in enumerate(each):
                saved = self.frame
                if held_at is not None:
                    dist, round_ = held_at
                    first_register = self.arith(Arith.MUL, round_, self.const(len(each), INDEX))
                    self.frame = Frame(dist, self.arith(Arith.ADD, first_register, self.const(step, INDEX)), coords)
                held = self.element(op.x, coords)
                self.frame = saved
                widened = self.cast(held.value, dtype)
                leaves.append(widened if held.valid is None else b.select(held.valid, widened, neutral))
        return halving(leaves, lambda left, right: combine(b, combining, left, right))

    def walk(self, shape: tuple[int, int], leaf: Callable[[Value], Value], op: CombineOp, dtype: Dtype) -> Value:
        """The leaves a thread folds alone, read in the order they lie in.

        `shape` is the number of leaves and of totals (`side_totals`). The totals grow side by side over `TREE_ROUNDS`
        leaves and join the blocks before them. The loops need no array and stay loops. The sums of 90,000 pairs of rows
        of 600 took an M4 Pro 1,071 us with a tree of rounds held in an array, and 211 so, with the same error
        (2026-12-24)."""
        (rounds, totals), b, none = shape, self.builder, self.const(0, INDEX)
        neutral = identity(b, op, dtype)

        def join(left: Value, right: Value) -> Value:
            return combine(b, op, left, right)

        def side_by_side(first: Value | None, steps: int) -> list[Value]:
            stop, inits = self.const(steps, INDEX), (neutral,) * totals
            with b.for_(Level.ELEMENTS, none, stop, inits=inits, name="j", notes=(LOOP_KEPT,)) as loop, self.scope():
                start = self.arith(Arith.MUL, loop.index, self.const(totals, INDEX))
                start = start if first is None else self.arith(Arith.ADD, first, start)
                places = [self.arith(Arith.ADD, start, self.const(p, INDEX)) if p else start for p in range(len(inits))]
                loop.yield_(*(join(total, leaf(place)) for total, place in zip(loop.carried, places, strict=True)))
            return list(loop.results)

        blocks, left = divmod(rounds, TREE_ROUNDS)
        total = neutral
        if blocks:
            stop = self.const(blocks, INDEX)
            with b.for_(Level.ELEMENTS, none, stop, inits=(neutral,), notes=(LOOP_KEPT,)) as loop, self.scope():
                first = self.arith(Arith.MUL, loop.index, self.const(TREE_ROUNDS, INDEX))
                block = halving(side_by_side(first, TREE_ROUNDS // totals), join)
                loop.yield_(join(loop.carried[0], block))
            total = loop.results[0]
        if left:
            steps, last = divmod(left, totals)
            held = side_by_side(self.const(rounds - left, INDEX), steps) if steps else [neutral] * totals
            ends = [join(held[p], leaf(self.const(rounds - last + p, INDEX))) for p in range(last)]
            total = join(total, halving([*ends, *held[last:]], join))
        return total

    def ordered(self, tree: Tree, leaf: Callable[[Value], Value], op: CombineOp, dtype: Dtype) -> Value:
        """The leaves `leaf(i)` combined in the order of `tree` by one thread, slowly: what a replay folds in place of
        this target's own order."""
        b = self.builder

        def offset(scale: int, outer: Value, inner: Value) -> Value:
            return self.arith(Arith.ADD, self.arith(Arith.MUL, outer, self.const(scale, INDEX)), inner)

        def totals(count: int, make: Callable[[Value], Value]) -> Value:
            held = self.local(dtype, count)
            with b.for_(Level.ELEMENTS, self.const(0, INDEX), self.const(count, INDEX), name="t") as loop, self.scope():
                b.store(held, loop.index, make(loop.index))
            return held

        match tree:
            case Chain(count=count):
                with (
                    b.for_(
                        Level.ELEMENTS,
                        self.const(0, INDEX),
                        self.const(count, INDEX),
                        inits=(identity(b, op, dtype),),
                        name="j",
                    ) as loop,
                    self.scope(),
                ):
                    loop.yield_(combine(b, op, loop.carried[0], leaf(loop.index)))
                return loop.results[0]
            case Halving(count=count):
                held, live, size = totals(count, leaf), count, 1 << max(count - 1, 0).bit_length()
                while size > 1:
                    size //= 2
                    if live > size:
                        stop = self.const(live - size, INDEX)
                        with b.for_(Level.ELEMENTS, self.const(0, INDEX), stop, name="h") as loop, self.scope():
                            partner = b.load(held, self.arith(Arith.ADD, loop.index, self.const(size, INDEX)))
                            b.store(held, loop.index, combine(b, op, b.load(held, loop.index), partner))
                    live = min(live, size)
                return b.load(held, self.const(0, INDEX))
            case Blocks(size=size, inner=inner, outer=outer):
                held = totals(
                    outer.leaves, lambda g: self.ordered(inner, lambda j: leaf(offset(size, g, j)), op, dtype)
                )
                return self.ordered(outer, lambda i: b.load(held, i), op, dtype)
            case Strides(lanes=lanes, inner=inner, outer=outer):
                held = totals(
                    lanes, lambda lane: self.ordered(inner, lambda j: leaf(offset(lanes, j, lane)), op, dtype)
                )
                return self.ordered(outer, lambda i: b.load(held, i), op, dtype)
        raise Refusal("tile.reduce", f"a replay pins it to `{tree}`, a tree this pass does not fold", None)

    def holds_registers(self, value: Value) -> bool:
        """Whether computing `value` reads a tile kept in registers, which the fold must name the register of."""
        pending, seen = [value], set[int]()
        while pending:
            each = pending.pop()
            if each.id in seen or not _is_tile(each):
                continue
            seen.add(each.id)
            home, site = self.homes.get(each.id), self.plan.producer.get(each.id)
            if isinstance(home, Registers):
                return True
            pending += site.op.operands() if home is None and site is not None else ()
        return False

    def elements(self, dist: Distribution, body: Callable[[Frame], None], *, trip: int = 1) -> None:
        """Loops over the registers of one thread: `body` gets the register, and the coordinates of its element.

        Each trip takes `trip` registers in turn, so the accesses of one trip are in flight together. The rounds in
        which every lane holds an element come first with nothing to check, since a check a round made the halves of
        1,000,000 values take an R9700 357 us where 1,048,576 took 18 (2026-12-25); what is left follows one a trip.

        A block of one thread, as on a CPU, loops over the axes of a tile of two axes or more (`axes`). A kernel that
        raises over a tile takes neither: the failure holds back the element whose index is the counter of the one loop
        over elements it stands in (`failure.element_trips`), and in the loops of `axes` a failed element held back its
        column in every later row (test_failing_element_placement, 2026-12-06)."""
        if self.threads == 1 and trip == 1 and not self.plan.raises and sum(extent > 1 for extent in dist.shape) > 1:
            self.axes(dist, body)
            return
        whole = self.plan.raises and (dist.padded or dist.full % trip)
        paired = 0 if whole else dist.full // trip * trip
        self._rounds(dist, body, range(paired), trip)
        self._rounds(dist, body, range(paired, dist.registers), 1)

    def _rounds(self, dist: Distribution, body: Callable[[Frame], None], registers: range, trip: int) -> None:
        """The loop of `elements` over `registers`. It checks a lane's element where a lane may hold none."""
        if not registers:
            return
        start, stop = (self.const(register // trip, INDEX) for register in (registers.start, registers.stop))
        with self.builder.for_(Level.ELEMENTS, start, stop, name="r") as loop, self.scope():
            self.counting.add(loop.index.id)
            for step in range(trip):
                register = (
                    loop.index
                    if trip == 1
                    else self.arith(
                        Arith.ADD, self.arith(Arith.MUL, loop.index, self.const(trip, INDEX)), self.const(step, INDEX)
                    )
                )
                position = self.position(dist, register)
                frame = Frame(dist, register, self.unravel(position, dist.shape, dist.order))
                saved, self.frame = self.frame, frame
                with self.when(
                    self.arith(Arith.LT, position, self.const(dist.elements, INDEX))
                    if registers.stop > dist.full
                    else None
                ):
                    body(frame)
                self.frame = saved

    def axes(self, dist: Distribution, body: Callable[[Frame], None]) -> None:
        """The registers of a thread that holds the whole tile, one loop an axis of more than one element, in the
        order the distribution takes them with the last innermost. Its registers stay in row-major order, while an
        operand that the inner axis does not move stays loop-invariant and the inner axis reads consecutive elements,
        which a CPU's loop vectorizer needs: a flat loop reads a row operand at `register / width`, a gather."""
        order = dist.order or tuple(range(len(dist.shape)))
        index: dict[int, Value] = {}
        with ExitStack() as loops:
            for axis in order:
                if dist.shape[axis] == 1:
                    index[axis] = self.const(0, INDEX)
                    continue
                extent = self.const(dist.shape[axis], INDEX)
                loop = loops.enter_context(self.builder.for_(Level.ELEMENTS, self.const(0, INDEX), extent, name="r"))
                loops.enter_context(self.scope())
                self.counting.add(loop.index.id)
                index[axis] = loop.index
            register = self.ravel([index[axis] for axis in order], [dist.shape[axis] for axis in order])
            frame = Frame(dist, register, tuple(index[axis] for axis in range(len(dist.shape))))
            saved, self.frame = self.frame, frame
            body(frame)
            self.frame = saved

    def framed[R](self, frame: Frame, body: Callable[[Frame], R]) -> R:
        """What `body` makes of `frame`, as the one of the loop being built."""
        saved, self.frame = self.frame, frame
        made = body(frame)
        self.frame = saved
        return made

    def runs[R](self, dist: Distribution, loads: Sequence[ops.TileLoad], body: Callable[[Sequence[Frame]], R]) -> None:
        """Loop over the runs of one thread's registers, and give `body` the frames of each run.

        The run's `loads` move as one vector first, where it lies whole inside their tensors."""
        with (
            self.builder.for_(
                Level.ELEMENTS, self.const(0, INDEX), self.const(dist.registers // dist.run, INDEX), name="u"
            ) as loop,
            self.scope(),
        ):
            self.counting.add(loop.index.id)
            first = self.arith(Arith.MUL, loop.index, self.const(dist.run, INDEX))
            registers = [self.arith(Arith.ADD, first, self.const(k, INDEX)) if k else first for k in range(dist.run)]
            frames = [Frame(dist, r, self.unravel(self.position(dist, r), dist.shape, dist.order)) for r in registers]
            each = [frame.coords for frame in frames]
            whole = self.conjoin(*(self.whole_run(load, each) for load in loads))
            for load in loads:
                self.preload(load, each, whole)
            with self.nearby(each):
                body(frames)

    def serial(self, count: int, body: Callable[[Value], None]) -> None:
        """A loop every thread runs over `count` positions, in order: a place for a collective."""
        with (
            self.builder.for_(Level.SERIAL, self.const(0, INDEX), self.const(count, INDEX), name="q") as loop,
            self.scope(),
        ):
            body(loop.index)

    def lane(self, lanes: int) -> Value:
        """The lane of this thread among `lanes`: its rank in a block that takes the whole tile, else the rank in its
        run of `lanes` threads, each of which holds a copy of the tile."""
        if lanes <= 1:
            return self.const(0, INDEX)
        thread = self.thread()
        return thread if lanes >= self.threads else self.arith(Arith.MOD, thread, self.const(lanes, INDEX))

    def first_copy(self, dist: Distribution) -> Value | None:
        """Whether this thread is in the first copy of the tile, the one that writes it out (None: the only copy)."""
        if dist.lanes >= self.threads or dist.local:
            return None
        return self.arith(Arith.LT, self.thread(), self.const(dist.lanes, INDEX))

    def position(self, dist: Distribution, register: Value) -> Value:
        lane = self.lane(dist.lanes)
        if dist.layout is TileLayout.BLOCKED:
            return self.arith(Arith.ADD, self.arith(Arith.MUL, lane, self.const(dist.registers, INDEX)), register)
        if dist.run > 1:
            run = self.const(dist.run, INDEX)
            span = self.const(dist.lanes * dist.run, INDEX)
            start = self.arith(Arith.MUL, self.arith(Arith.DIV, register, run), span)
            within = self.arith(Arith.ADD, self.arith(Arith.MUL, lane, run), self.arith(Arith.MOD, register, run))
            return self.arith(Arith.ADD, start, within)
        return self.arith(Arith.ADD, self.arith(Arith.MUL, register, self.const(dist.lanes, INDEX)), lane)

    def unravel(self, position: Value, shape: Sequence[int], order: Sequence[int] = ()) -> tuple[Value, ...]:
        """The coordinates of the row-major `position` of an element of a tile of `shape`.

        Its axes are taken in `order` when one is given. The position lies inside the tile, so the axes before the last
        one above 1 are 0 and that axis is the position: a line's tile of 1 by 10,240 divides nothing an element."""
        if order:
            found = self.unravel(position, tuple(shape[a] for a in order))
            return tuple(found[order.index(axis)] for axis in range(len(shape)))
        found = []
        for axis in range(len(shape) - 1, 0, -1):
            if prod(shape[:axis]) == 1:
                return (*[self.const(0, INDEX)] * axis, position, *reversed(found))
            found.append(self.arith(Arith.MOD, position, self.const(shape[axis], INDEX)))
            position = self.arith(Arith.DIV, position, self.const(shape[axis], INDEX))
        found.append(position)
        return tuple(reversed(found))

    def ravel(self, coords: Sequence[Value], shape: Sequence[int], order: Sequence[int] = (), pad: int = 0) -> Value:
        """The row-major position of `coords` in a tile of `shape`.

        Its axes are taken in `order` when one is given, each row of the last axis is `pad` elements longer, and the
        coordinates are read at 0 along an axis of extent 1."""
        if order:
            coords, shape = tuple(coords[a] for a in order), tuple(shape[a] for a in order)
        where = self.const(0, INDEX)
        for at, (coord, extent) in enumerate(zip(coords, shape, strict=True)):
            row = extent + pad * (at == len(shape) - 1)
            where = self.arith(
                Arith.ADD,
                self.arith(Arith.MUL, where, self.const(row, INDEX)),
                self.const(0, INDEX) if extent == 1 else coord,
            )
        return where

    @contextmanager
    def scope(self) -> Generator[None]:
        """A region of the kernel: what it computes is not visible after it."""
        self.memo.append({})
        self.made.append({})
        self.loads.append({})
        try:
            yield
        finally:
            self.memo.pop()
            self.made.pop()
            self.loads.pop()

    @contextmanager
    def when(self, cond: Value | None) -> Generator[None]:
        """The body runs only where `cond` holds; with None it always runs."""
        if cond is None:
            yield
            return
        with self.builder.if_(cond) as branch, branch.then(), self.scope():
            yield

    def guarded(self, cond: Value, make: Callable[[], Value], zero: Value) -> Value:
        """`make()` where `cond` holds, else `zero`."""
        with self.builder.if_(cond, (zero.type,)) as branch:
            with branch.then(), self.scope():
                branch.yield_(make())
            with branch.orelse():
                branch.yield_(zero)
        return branch.results[0]

    def canon(self, value: Value) -> tuple:
        """The key of `value` among the kernel's own values and the ones this pass makes."""
        return self.plan.canon(value) if value.id in self.plan.scalar else ("value", value.id)

    def arith(self, op: Arith, lhs: Value, rhs: Value, *, no_wrap: bool = False) -> Value:
        """`lhs op rhs` on indices: computed where both are constants, left out where it changes nothing, and made once
        in the region it is first needed. `no_wrap` marks a sum or product the caller knows never wraps, which lets the
        backend widen it into a pointer step."""
        a, c = (self.known.get(v.id) for v in (lhs, rhs))
        a, c = (n if isinstance(n, int) and not isinstance(n, bool) else None for n in (a, c))
        if a is not None and c is not None and op in FOLD and (folded := FOLD[op](a, c)) is not None:
            return self.const(folded, lhs.type)
        if (op is Arith.ADD and a == 0) or (op is Arith.MUL and a == 1):
            return rhs
        if (op in (Arith.ADD, Arith.SUB) and c == 0) or (op in (Arith.MUL, Arith.DIV) and c == 1):
            return lhs
        if op is Arith.MUL and 0 in (a, c):
            return lhs if a == 0 else rhs
        if op in (Arith.DIV, Arith.MOD) and c is not None and c > 1 and (split := self.split(lhs, c)) is not None:
            whole, rest = split
            if op is Arith.MOD:
                return self.arith(Arith.MOD, rest, rhs)
            return self.arith(Arith.ADD, whole, self.arith(Arith.DIV, rest, rhs), no_wrap=True)
        if op in (Arith.DIV, Arith.MOD) and c is not None and c > 1 and c & (c - 1) == 0:
            op, bits = (Arith.SHR, c.bit_length() - 1) if op is Arith.DIV else (Arith.AND, c - 1)
            rhs = self.const(bits, rhs.type)
        key = (str(op), self.canon(lhs), self.canon(rhs), no_wrap)
        for scope in reversed(self.made):
            if key in scope:
                return scope[key]
        self.made[-1][key] = made = self.builder.binary(op, lhs, rhs, attrs=(ops.NO_WRAP,) if no_wrap else ())
        self.formed[made.id] = (op, lhs, rhs)
        return made

    def split(self, value: Value, divisor: int) -> tuple[Value, Value] | None:
        """`value` as `whole * divisor + rest`, where it is a sum of a product by a multiple of `divisor` and another
        term, both never negative: the quotient by `divisor` is then `whole` plus the rest's, and the remainder the
        rest's. A cyclic tile's position `r * lanes + lane` splits so, which leaves its row affine in the register.
        Neither the quotient nor `whole` exceeds `value`, so neither wraps."""
        match self.formed.get(value.id):
            case (Arith.ADD, left, right):
                for product, rest in ((left, right), (right, left)):
                    match self.formed.get(product.id):
                        case (Arith.MUL, factor, scale) if (
                            isinstance(times := self.known.get(scale.id), int)
                            and times % divisor == 0
                            and self.never_negative(factor)
                            and self.never_negative(rest)
                        ):
                            ratio = self.const(times // divisor, factor.type)
                            return self.arith(Arith.MUL, factor, ratio, no_wrap=True), rest
        return None

    def never_negative(self, value: Value) -> bool:
        """Whether an index is never negative: the thread's rank, a register loop's index, one `nonnegative` knows,
        a known number from zero, or a sum, product, quotient, remainder or mask of such."""
        if value.id in self.counting or self.plan.nonnegative(value):
            return True
        match self.formed.get(value.id):
            case (Arith.ADD | Arith.MUL | Arith.DIV | Arith.MOD | Arith.SHR | Arith.AND, left, right):
                return self.never_negative(left) and self.never_negative(right)
        return isinstance(number := self.known.get(value.id), int) and number >= 0

    def conjoin(self, *conditions: Value | None) -> Value | None:
        """All of `conditions` that are given, each once, or None where none is."""
        held = list(dict.fromkeys(c for c in conditions if c is not None))
        if not held:
            return None
        found = held[0]
        for other in held[1:]:
            found = self.builder.binary(Arith.LAND, found, other)
        return found

    def true(self) -> Value:
        return self.const(True, U1)

    def thread(self) -> Value:
        if self._thread is None:
            self._thread = self.builder.value(INDEX, "thread")
            self.hoisted.append(ops.Index(IndexKind.THREAD_RANK, results=(self._thread,)))
            self.counting.add(self._thread.id)
        return self._thread

    def const(self, value: ConstValue, type_: Type, why: str = "tile geometry") -> Value:
        """A constant of the kernel's top, shared by every use."""
        key = (repr(value), type_)
        if key not in self.consts:
            made = self.builder.value(type_)
            self.hoisted.append(ops.Const(value, Provenance.derived(why), results=(made,)))
            self.consts[key] = made
            self.known[made.id] = value
        return self.consts[key]

    def typed(self, value: Value, dtype: Dtype) -> Value:
        """`value` as `dtype`: a Python number takes the dtype, and a value of another dtype is converted."""
        have = value.type
        if have == dtype:
            return value
        if isinstance(have, Dtype) and have.is_py:
            made = self.plan.scalar.get(value.id)
            if isinstance(made, ops.Const):
                return self.const(made.value, dtype, str(made.provenance))
        return self.cast(value, dtype)

    def cast(self, value: Value, dtype: Dtype) -> Value:
        """`value` as `dtype`, converted once in the region it is first needed."""
        if value.type == dtype:
            return value
        if isinstance(number := self.known.get(value.id), int) and not isinstance(number, bool) and dtype.is_int:
            return self.const(number, dtype)
        key = (f"cast {dtype}", self.canon(value), None)
        for scope in reversed(self.made):
            if key in scope:
                return scope[key]
        self.made[-1][key] = made = self.builder.cast(value, dtype)
        return made

    def index(self, value: Value, width: Dtype = I64) -> Value:
        return self.cast(self.lookup(value), width)

    def local(self, dtype: Dtype, count: int) -> Value:
        made = self.builder.value(PtrType(Space.LOCAL, dtype))
        self.hoisted.append(ops.AllocLocal(dtype, count, results=(made,)))
        return made

    def stage(self, dtype: Dtype, count: int) -> Value:
        self.shared_used += count * max(dtype.storage_bytes, 1)
        if self.shared_used > self.shared_budget:
            raise Refusal(
                "tile",
                f"staging needs {self.shared_used} bytes of block-shared memory, the target has {self.shared_budget}",
            )
        made = self.builder.value(PtrType(Space.SHARED, dtype))
        self.hoisted.append(ops.AllocShared(dtype, count, results=(made,)))
        return made

    def note(self, op: Op, what: str, dist: Distribution) -> None:
        self.notes.append(
            Decision(
                "tiles",
                what,
                f"{dist.elements} elements, size class {self.plan.machine.size_class(dist.elements)}: "
                f"{dist.lanes} lanes of {dist.registers} registers each, "
                f"{dist.layout}" + (", the last register padded" if dist.padded else ""),
                op.span,
            )
        )


PURE = (ops.Const, ops.Unary, ops.Binary, ops.Math, ops.Select, ops.Cast, ops.Index, ops.Extract, ops.PtrAdd, ops.Load)
TRANSPARENT = (ops.TileRaise, ops.TileStore, ops.MakeView, ops.ViewDim, *PURE)


def prune(kernel: Kernel) -> Kernel:
    """The kernel without the operations that only compute what nothing reads."""
    read = {v.id for v in (*kernel.launch.grid, *kernel.launch.block, *(w.count for w in kernel.workspaces))}
    body = without_unread(kernel.body, read, may_go=_is_pure)
    return replace(kernel, body=body)


def _is_pure(op: Op) -> bool:
    """Whether an operation only gives its results: a pure one, or a branch whose arms are pure."""
    return isinstance(op, PURE) or (isinstance(op, ops.If) and all(map(_computes, op.regions())))


def _computes(region: Region) -> bool:
    """Whether a region only computes values: it stores, fences and fails nothing."""
    return all(isinstance(op, ops.Yield) or _is_pure(op) for op in region.ops)


class _FoldFlips(Rewriter):
    """A scan that is flipped before and after, along its own axis, scans the other way: `flip(scan(flip(x)))` is the
    reverse scan of `x`, so the flips take no stage."""

    def __init__(self, kernel: Kernel) -> None:
        users, definers = uses(kernel), defs(kernel)
        self.opened: set[int] = set()
        self.closed: dict[int, Value] = {}
        self.reversed: set[int] = set()
        for op in walk(kernel.body):
            if not isinstance(op, ops.TileScan):
                continue
            before, after = definers.get(op.x), users.get(op.results[0], [])
            if (
                isinstance(before, ops.Flip)
                and before.axis == op.axis
                and users.get(op.x) == [op]
                and len(after) == 1
                and isinstance(after[0], ops.Flip)
                and after[0].axis == op.axis
            ):
                self.opened.add(before.results[0].id)
                self.closed[after[0].results[0].id] = op.results[0]
                self.reversed.add(op.results[0].id)

    def visit_Flip(self, op: ops.Flip) -> None:
        if op.results[0].id in self.opened:
            self.bind(op.results[0], self.lookup(op.x))
        elif (scan := self.closed.get(op.results[0].id)) is not None:
            self.bind(op.results[0], scan)
        else:
            self.copy(op)

    def visit_TileScan(self, op: ops.TileScan) -> None:
        if op.results[0].id in self.reversed:
            op = replace(op, reverse=not op.reverse)
        self.copy(op)


class TilesPass(Pass):
    """Lowers every tile operation of the kernel to the loops of a thread. A tile the pass cannot take is refused by
    name, and the kernel falls back to today's path."""

    def run(self, kernel: Kernel, context: Context) -> Kernel:
        kernel = _FoldFlips(kernel).run(kernel)
        order = kernel.contract.reduction_order if kernel.contract is not None else ReductionOrder.ROUTINE
        machine = Machine(target=context.target, threads=context.threads, order=order)
        facts = context.facts
        if context.target.warp_size == 1:
            facts = tuple(replace(each, unit=None) for each in facts)
        return Lowering(Plan(kernel, machine, context.trees, facts), context).run(kernel)


__all__ = ["Distribution", "TilesPass"]
