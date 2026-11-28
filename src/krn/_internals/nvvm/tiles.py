"""Prints the register tiles of a kernel as element loops over local arrays. A tile expression is evaluated one element
at a time: an element is a value and an i1 that says whether its lane is valid. A tile loaded past its tensor's edge is
an invalid lane that reads as zero, and a store skips the invalid lanes and the cells outside its destination. A tile
variable keeps the values and the validity of its elements in two local arrays of its shape.
"""

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, TypeGuard

from ...compiler.admission import STATIC_SHARED_BYTES
from ...compiler.blocks import unlowered
from ...compiler.dtypes import F16, F32, I32, Dtype, Kind, sint
from ...compiler.ir import (
    LIBM_PREFIX,
    TABLE_PREFIX,
    Accumulate,
    Arange,
    Binary,
    Bitcast,
    BlockBody,
    Blocked,
    Cast,
    Const,
    Conv,
    CopyIssue,
    Expr,
    Fill,
    Fn,
    FragmentRead,
    FromFragment,
    Intrinsic,
    Local,
    Math,
    Op,
    Pad,
    Raise,
    Reduce,
    Reduction,
    Relayout,
    Repeat,
    Reshape,
    Reverse,
    RingRead,
    Scan,
    ScanOp,
    Select,
    SliceExpr,
    TensorRef,
    TileAssign,
    TileLoad,
    TileStore,
    TileType,
    Transpose,
    Truncate,
    Unary,
    Unfold,
    Var,
    inlined,
    is_elementwise,
    mentions,
    qualified,
    tile_axes,
)
from ...compiler.lanes import (
    Layout,
    LayoutKind,
    exchange_layout,
    keepdims_broadcast,
    lane_map,
    transposed_layout,
)
from ...compiler.layout import SHARED_ALIGNMENT, WARP_LANES, SharedLayout, ring_layout
from ...compiler.matrix import MMA_DEPTH, ROUTE_MMA, Products, plane, scratch_shape, stage_key
from ...compiler.space import nested
from ...compiler.validity import children
from ...errors import Span, TargetError
from ...frontend.blocks import BLOCK_TEMPLATES, BlockKind
from ...frontend.memory import Space
from ..dataclass import value
from .address import SHARED_SPACE, SharedAddress, TileAddress
from .asynchrony import sized
from .boxes import Boxes, tensor_extent
from .coordinates import warp_lanes, warp_shift
from .distribute import (
    TREE_DTYPES,
    Distribution,
    Fragment,
    FragmentDistribution,
    block_origin,
    in_place,
    reads_in_place,
    untabled,
)
from .exchange import Exchange
from .failure import Failure
from .function import Function
from .literal import Literal
from .llvm_type import TARGET, ScalarType
from .memory import GLOBAL_SPACE, Memory
from .mma import MMAProduct
from .names import llvm_name
from .pipeline import CopyRing, Ring
from .pointer import bare
from .reduce_tree import PARTIAL, PARTIAL_COUNT, LaneTree
from .scalars import constant_count
from .simdgroup import BLOCK, ZERO, Accumulators, SimdgroupMatrix
from .tables import Tables

if TYPE_CHECKING:
    from ...facts.targets import Target
    from .scalars import Scalars

type Guard = Callable[[Callable[[], None]], None]  # runs a tensor write unless the lane has failed
TRUE = "true"
VALID = "i1"
INT32_MAX = (1 << 31) - 1  # the largest count an int32 lane tree holds
CHUNK_BYTES = (16, 8, 4)  # the cp.async sizes a copy chunk may take, widest first
NEGATIVE_START = (
    "a ring copy takes the valid elements of each chunk as a prefix, which holds only while the last-axis start is "
    "never negative: a loop index, a block origin or a non-negative constant. A start below zero would copy each chunk "
    "from its invalid lanes, so it is refused here rather than printed"
)
COUNT_OPEN = "a reduction over more than 2**31 - 1 elements, whose valid count the int32 lane tree cannot hold"
COUNT_INSTEAD = "reduce a shorter axis, or sum the halves of the row separately"
NODE_OPEN = "the NVVM printer lowers this tile expression in a later item (#nvvm-tiles)"
SELF_READ = "an accumulate whose operand reads its own accumulator writes elements the product still reads"
SELF_READ_INSTEAD = "compute the product in its own tile variable, then add it to the accumulator"
HELD_OPEN = "a relayout or a fragment is held in its layout's lanes' registers, and this read is at other coordinates"
HELD_INSTEAD = "read it through `fragment()`, or read the tile through an elementwise step in the same layout"
# the nodes that compute each element from its own lane's values, so a relayout under them is read in its own frame
ELEMENTWISE = (Binary, Bitcast, Cast, Local, Math, Select, Truncate, Unary)


@dataclass(frozen=True)
class Element:
    """One element of a tile: its value, and the i1 that says whether its lane is valid."""

    value: str
    valid: str


@value
class Stage:
    """A tile held in block-shared memory for the reads of other lanes: its values and, unless every element is valid
    (a fill), its validity, one byte array each, addressed under `layout` at the row and column of each element."""

    values: str
    valids: str | None
    layout: SharedLayout
    shape: tuple[int, ...]
    element: str
    align: int


class _RingTile(TileAddress):
    """The pointers of one tile of a copy ring. The tile is stored row-major and unpadded in its stage of the iteration,
    which the ring's slot names, so a matrix unit reads its blocks from the copy with no stage of its own."""

    def __init__(self, tiles: Tiles, ring: Ring, stage: int, span: Span | None) -> None:
        self.tiles, self.ring, self.stage, self.span = tiles, ring, stage, span
        self.slot = tiles.function.load(ring.slot)

    def pointer(self, row: str, col: str) -> str:
        cell = self.tiles._ring_cell(self.ring, self.stage, (row, col), self.slot)
        return bare(self.tiles.scalars.memory.address(self.ring.buffer, (cell,), self.span))


class Access(Enum):
    """How a tile expression reads one of its operands. `IN_PLACE` reads it at the reader's coordinates. `BROADCAST` is
    a keepdims operand, staged when it is a distributed variable. `GATHER` reads it at other coordinates, staged when
    it reads a distributed variable."""

    IN_PLACE = auto()
    BROADCAST = auto()
    GATHER = auto()


def _same(value: str) -> str:
    return value


def _as_is(element: Element) -> Element:
    return element


class Tiles:
    """Prints tile assignments and stores into one function, and evaluates tile expressions element by element. `lanes`
    is the threads per block the kernel runs with, which orders the lane tree of a float reduction, and `failure` is
    the kernel's failure state, which suppresses the reads of a failed lane (None when the kernel has no records).
    `shared_budget` is the block-shared bytes the kernel leaves to its staged tiles, and `declare_shared` declares the
    global of each staged array. `distributed` names the tile variables that each lane keeps in its own registers.
    `products` is the route and frame of each product of the body, planned before the body prints (see `plan_products`).
    `masked` names the tile variables that can hold invalid lanes, whose boxes a count's logical rows read (see
    `boxes.py`)."""

    def __init__(
        self,
        function: Function,
        scalars: Scalars,
        lanes: int,
        failure: Failure | None,
        shared_budget: int = STATIC_SHARED_BYTES,
        distributed: frozenset[str] = frozenset(),
        masked: frozenset[str] = frozenset(),
        *,
        target: Target,
        products: Products,
    ) -> None:
        self.function = function
        self.scalars = scalars
        self.lanes = lanes
        self.failure = failure
        self.shared_budget = shared_budget
        self.arrays = scalars.memory.shared
        self.distributed = distributed
        self.target = target
        self.products = products
        self.boxes = Boxes(function, scalars, masked)
        self._register: str | None = None  # the register of the distributed frame being printed
        self._spent = 0  # the staged bytes so far, which every stage of the kernel shares
        self._stages: dict[int | str, Stage] = {}  # the stage of each broadcast variable, by `_stage_key`
        self._tables: dict[
            int, str
        ] = {}  # the local arrays that hold the outputs of each tabled reduction, by identity
        self._bound: dict[str, Element] = {}  # the element of each `Local` the expression being printed reads by name
        self._wide: dict[TileLoad, str] = {}  # the element of each tile load of a wide store's run
        self._blocks: dict[str, Callable[[tuple[str, ...]], Element]] = {}  # the block of each map body being printed
        self._rings: dict[str, Ring] = {}  # the copy rings of the staged loops printed so far, by buffer name
        self._moved: dict[int, str] = {}  # the local arrays of this lane's registers of each relayout and fragment
        self._flags: dict[int, str] = {}  # the i1 that says every operand lane of each reshape is valid, by identity
        self._frame_layout: Layout | Fragment | None = None  # the frame being printed, with `_register`
        self._scratch_tile: SharedAddress | None = None  # the scratch blocks of the simdgroup accumulators

    def assign(self, stmt: TileAssign) -> None:
        """`var = value`: every element of the value is kept in the variable's local arrays, one for its values and one
        for its validity. A distributed variable keeps the elements of this lane's registers instead, and a variable
        in simdgroup accumulators keeps its fill in those."""
        tile = stmt.var.type
        if not isinstance(tile, TileType):
            raise TargetError(
                f"the variable {stmt.var.name}",
                TARGET,
                NODE_OPEN,
                "write the tile update as a plain assignment to the variable, which this target lowers",
                span=stmt.span,
            )
        name = stmt.var.name
        if name in self.boxes.masked:
            self.boxes.declare(name, len(tile.shape))
            self.boxes.store(name, self.boxes.box(stmt.value))
        if (kept := self._accumulators(stmt.var)) is not None:
            self._fill_kept(stmt, kept)
            return
        frame = self._frame(stmt.var)
        slots = _count(tile.shape) if frame is None else frame.registers
        self.function.array(name, ScalarType.of(tile.dtype, stmt.span), slots)
        self.function.array(f"{name}.valid", VALID, slots)

        def keep(idx: tuple[str, ...], slot: str, _inside: str) -> None:
            element = self.element(stmt.value, idx)
            self._store_local(name, ScalarType.of(tile.dtype, stmt.span), _alignment(tile.dtype), slot, element.value)
            self._store_local(f"{name}.valid", VALID, 1, slot, element.valid)

        self._prepare_statement(stmt.value, frame is not None)
        self._tabulate(stmt.value)
        self._elements(tile.shape, frame, keep)

    def raise_masked(self, stmt: Raise, cond: Expr, item: Var | None) -> None:
        """A masked raise: each lane tests the elements of `cond` that it owns, and reports each failing one with the
        values of that element. The elements of a distributed condition are the lane's own registers; a replicated one
        runs over every element, and only the lane that owns an element reports it. A lane that has failed already, by
        a scalar record or an earlier masked raise, reports nothing, since its failure holds its later raises back. The
        failure of an element of a distributed condition is that element's alone: the lane's other elements go on, and
        so do the lane's later statements over the same tile (`Failure.in_element`)."""
        failure = self.failure
        assert failure is not None, "a masked raise is captured only in a kernel with a failure transport"
        frame = self._frame(cond)
        for expr in (cond, *stmt.values):
            self._prepare_statement(expr, frame is not None)
            self._tabulate(expr)
        tile = cond.type
        assert isinstance(tile, TileType), "a masked raise has a tile condition"
        f, entered = self.function, failure.failed()
        per_element = isinstance(frame, Layout) and failure.keeps(frame)

        def fire(idx: tuple[str, ...], _slot: str, inside: str) -> None:
            element = self.element(cond, idx)
            owned = inside if frame is not None else self._owned(tile, idx)
            running = f.compute(f"xor i1 {failure.failed() if per_element else entered}, true")
            taken, skipped = f.label("raise.element"), f.label("raise.skip")
            f.emit(
                f"br i1 {self._all((element.valid, owned, element.value, running))}, label %{taken}, label %{skipped}"
            )
            f.open(taken)
            values = [self.element(v, idx).value if v.shape else self.scalars.value(v) for v in stmt.values]
            failure.element(stmt, values, item)
            f.emit(f"br label %{skipped}")
            f.open(skipped)

        self._elements(cond.shape, frame, fire)

    def _owned(self, tile: TileType, idx: tuple[str, ...]) -> str:
        """Whether this lane owns the element at `idx` of a tile of type `tile`, which its layout deals to the lanes."""
        layout = lane_map(tile.layout, tile.shape, self.lanes)
        linear = self._linear(tile.shape, idx)
        if layout.kind is LayoutKind.CYCLIC:
            owner = self.function.compute(f"urem i64 {linear}, {layout.lanes}")
        else:
            owner = self.function.compute(f"udiv i64 {linear}, {layout.registers}")
        return self.function.compute(f"icmp eq i64 {owner}, {self._lane()}")

    def store(self, stmt: TileStore, guard: Guard) -> None:
        """`tensor[slices] = value`: each valid element inside the destination is stored at its cell.
        The others are skipped. The element is computed in every lane, since it may hold a collective; `guard` wraps
        only the write, so a lane that has failed skips the store and nothing else. A distributed value is written from
        this lane's registers, and a padding register writes nothing. A value that reads its own destination through a
        block or a reduction is staged before the first store, so no lane reads an element that another lane has
        already stored. A variable in simdgroup accumulators is stored by `_store_kept`."""
        if (kept := self._accumulators(stmt.value)) is not None:
            self._store_kept(stmt, kept, guard)
            return
        frame = self._frame(stmt.value)
        self._prepare_statement(stmt.value, frame is not None)
        self._tabulate(stmt.value)
        staged = None
        if _rereads(stmt):
            tile = stmt.value.type
            assert isinstance(tile, TileType), "a tile store stores a tile"
            self._stage(stmt.value, tile)
            staged = self._stages[stage_key(stmt.value)]
        elif (width := self._wide_store(stmt, frame)) > 1:
            self._store_runs(stmt, width, guard)
            return

        def write(idx: tuple[str, ...], _slot: str, inside: str) -> None:
            element = self.element(stmt.value, idx) if staged is None else self._staged_read(staged, idx)
            self._write(stmt, idx, element, inside, guard)

        self._elements(stmt.value.shape, frame, write)

    def _wide_store(self, stmt: TileStore, frame: Layout | Fragment | None) -> int:
        """How many elements of a row one vector access moves in the store `stmt`, 1 for one at a time.

        A store moves wide when its value is elementwise over loads of launch tensors of its own shape, its lanes are
        dealt the elements cyclically and every tensor holds whole elements of a byte or more; the width is the most
        that fit in the dialect's `wide_store_bytes` of the widest element and divide the row. The host's lanes are
        fibers on small stacks, so its dialect moves one element at a time.

        A kernel with a masked raise anywhere never moves wide. The raise keeps the failed bit of an element in the lane
        that owns it in the element map of its tile (`Failure.in_element`), and a run deals a lane the `width` elements
        of one row instead: the bits of those elements sit in the `width` lanes that own them, in other warps, and no
        barrier orders their raise before this store, so the lane could read none of them and would store the elements
        that failed. A kernel whose failure state holds scalar raises only keeps the wide store, in which a lane that
        has failed loads zeros and stores nothing."""
        tile = stmt.value.type
        loads = _elementwise_loads(stmt.value)
        if (
            (self.failure is not None and self.failure.masked_raises)
            or loads is None
            or not isinstance(frame, Layout)
            or frame.kind is not LayoutKind.CYCLIC
            or not isinstance(tile, TileType)
        ):
            return 1
        refs = (stmt.tensor, *(load.tensor for load in loads))
        dtypes = [Memory.element(ref, stmt.span) for ref in refs]
        if any(ref.space is not Space.GLOBAL for ref in refs) or any(
            d.sub_byte or d.part is not None or (d.is_int and d.bits < 8) for d in dtypes
        ):
            return 1
        width = self.function.dialect.wide_store_bytes // max(d.storage_bytes for d in dtypes)
        while width > 1 and tile.shape[-1] % width:
            width //= 2
        return width

    def _store_runs(self, stmt: TileStore, width: int, guard: Guard) -> None:
        """Stores the value of `stmt` in runs of `width` elements of a row, dealt cyclically to the lanes.

        A run that lies whole inside every tensor, along a last axis of stride 1 and at an address aligned to its
        bytes, reads each tensor with one vector load and writes with one vector store; any other run, at an edge or
        misaligned, moves its elements one at a time. A lane that has failed loads zeros and stores nothing, as a
        scalar access does; the kernel has no masked raise (`_wide_store`), so no element is pending."""
        f, tile = self.function, stmt.value.type
        assert isinstance(tile, TileType), "a tile store stores a tile"
        loads = _elementwise_loads(stmt.value) or ()
        assert loads, "a wide store is elementwise over its loads"
        runs = (*tile.shape[:-1], tile.shape[-1] // width)
        unit = self._all(
            f.compute(f"icmp eq i64 {Memory.stride(ref, max(a for a, sl in enumerate(slices) if not sl.squeeze))}, 1")
            for ref, slices in ((stmt.tensor, stmt.slices), *((load.tensor, load.slices) for load in loads))
        )

        def run(idx: Sequence[str], _slot: str, inside: str) -> None:
            first = (*idx[:-1], f.compute(f"mul i64 {idx[-1]}, {width}"))
            last = (*first[:-1], f.compute(f"add i64 {first[-1]}, {width - 1}"))
            elements = [(*first[:-1], f.compute(f"add i64 {first[-1]}, {k}")) for k in range(width)]
            places = [(stmt.tensor, stmt.slices), *((load.tensor, load.slices) for load in loads)]
            pointers, checks = [], [inside, unit]
            for ref, slices in places:
                cells, inner = self._cells(ref, slices, first)
                checks += [*inner, *self._cells(ref, slices, last)[1]]
                dtype = Memory.element(ref, stmt.span)
                pointer = self.scalars.memory.address(ref, cells, stmt.span)
                address = f.compute(f"ptrtoint {pointer} to i64")
                aligned = f.compute(f"and i64 {address}, {width * dtype.storage_bytes - 1}")
                checks.append(f.compute(f"icmp eq i64 {aligned}, 0"))
                pointers.append((pointer, dtype))

            def vector() -> None:
                vectors = [self._vector_access(pointer, dtype, width, None) for pointer, dtype in pointers[1:]]
                values = []
                for k, coords in enumerate(elements):
                    self._wide = {
                        load: f.compute(f"extractelement {kind} {loaded}, i32 {k}")
                        for load, (kind, loaded) in zip(loads, vectors, strict=True)
                    }
                    values.append(self.element(stmt.value, coords).value)
                self._wide = {}

                def store() -> None:
                    pointer, dtype = pointers[0]
                    self._vector_access(pointer, dtype, width, values)

                guard(store)

            def single() -> None:
                for coords in elements:
                    self._write(stmt, coords, self.element(stmt.value, coords), inside, guard)

            self._choose(self._all(checks), vector, single)

        self._elements(runs, lane_map(LayoutKind.CYCLIC, runs, self.lanes), run)

    def _vector_access(self, pointer: str, dtype: Dtype, width: int, values: list[str] | None) -> tuple[str, str]:
        """The type and value of the vector of `width` elements of `dtype` at the aligned `pointer`.

        It is loaded, zeros in a lane that has failed, or `values` are stored there as one vector."""
        f, element = self.function, str(ScalarType.of(dtype, None))
        kind = f"<{width} x {element}>"
        target, align = self._vector_pointer(pointer, element, kind), width * dtype.storage_bytes
        if values is None:

            def load() -> str:
                return f.compute(f"load {kind}, {target}, align {align}")

            if self.failure is None:
                return kind, load()
            return kind, self.failure.value_unless_failed(kind, "zeroinitializer", load)
        packed = "undef"
        for k, held in enumerate(values):
            packed = f.compute(f"insertelement {kind} {packed}, {element} {held}, i32 {k}")
        f.emit(f"store {kind} {packed}, {target}, align {align}")
        return kind, packed

    def _write(self, stmt: TileStore, idx: tuple[str, ...], element: Element, inside: str, guard: Guard) -> None:
        """Stores `element` at the cell of `idx` in the destination of `stmt`, when it belongs there.
        It does when it is valid, this lane holds it (`inside`) and the cell lies inside the tensor."""
        cells, conditions = self._cells(stmt.tensor, stmt.slices, idx)
        self._guarded(
            self._all((element.valid, inside, *conditions)),
            lambda: guard(lambda: self.scalars.memory.write(stmt.tensor, cells, element.value, stmt.span)),
        )

    def _guarded(self, condition: str, body: Callable[[], None]) -> None:
        """Runs `body` in a block that only the lanes where the i1 `condition` holds enter."""
        taken, skipped = self.function.label("guard.taken"), self.function.label("guard.skip")
        self.function.emit(f"br i1 {condition}, label %{taken}, label %{skipped}")
        self.function.open(taken)
        body()
        self.function.emit(f"br label %{skipped}")
        self.function.open(skipped)

    def _accumulators(self, expr: Expr) -> Accumulators | None:
        """The simdgroup accumulators that keep the tile variable `expr`, or None when it has none.
        A variable the plan keeps in fragments has them, on a target whose matrix unit holds 8x8 blocks that no lane
        reads."""
        if not (isinstance(expr, Var) and expr.name in self.products.fragments):
            return None
        tile = expr.type
        if not self.function.dialect.simdgroup_matrix or not isinstance(tile, TileType):
            return None
        m, n = tile.shape
        return Accumulators(self.function, expr.name, Fragment(shape=(m, n), warps=self.lanes // WARP_LANES))

    def _scratch(self, span: Span | None) -> tuple[SharedAddress, str, int]:
        """The scratch of the simdgroup accumulators in block-shared memory, declared once.
        It is one 8x8 float32 block for each simdgroup, through which a block passes when its elements cannot stay in
        the unit (a fill that is not zero, and a block at the edge of its tensor). Returns the tile, the row of this
        lane's simdgroup in it, and its row length in elements. A simdgroup barrier orders each use, since only its own
        lanes touch its block."""
        if self._scratch_tile is None:
            layout, size = plane(scratch_shape(self.lanes), F32.storage_bytes)
            symbol = f"@{self.function.generated('scratch')}"
            declare = self._reserve(size, "the scratch blocks of the simdgroup accumulators", span)
            declare(symbol, "i8", size, SHARED_ALIGNMENT, 1)
            self._scratch_tile = SharedAddress(self.function, symbol, layout, self.arrays)
        shared = self._scratch_tile
        row = self.function.compute(f"mul i64 {self._lane_in_warp()[1]}, {BLOCK}")
        return shared, row, shared.layout.swizzle.row_stride // F32.storage_bytes

    def _scratch_elements(self, body: Callable[[str, str], None]) -> None:
        """Runs `body` with the row and column, inside an 8x8 block, of each element this lane holds.
        A simdgroup's 32 lanes deal the 64 elements in row-major order, two to a lane."""
        function, lane = self.function, self._lane_in_warp()[0]
        for half in (0, WARP_LANES):
            position = function.compute(f"add i64 {lane}, {half}")
            body(function.compute(f"lshr i64 {position}, 3"), function.compute(f"and i64 {position}, {BLOCK - 1}"))

    def _simdgroup_barrier(self) -> None:
        self.function.dialect.warp_sync(self.function, "-1")

    def _fill_kept(self, stmt: TileAssign, kept: Accumulators) -> None:
        """`var = fill` for a variable in simdgroup accumulators.
        A zero fill is the unit's own zero block. Any other constant is written by the lanes of each simdgroup to its
        scratch block, which the simdgroup loads as the value of every block it keeps."""
        f, fill = self.function, stmt.value
        assert isinstance(fill, Fill), "a variable in simdgroup accumulators is assigned only fills"
        constant = float(fill.value.value)
        block = ZERO
        if constant != 0.0 or math.copysign(1.0, constant) < 0:
            shared, base, stride = self._scratch(stmt.span)
            literal = Literal.of(fill.value.value, F32, stmt.span)

            def write(row: str, col: str) -> None:
                pointer = self._shared("float", shared.pointer(f.compute(f"add i64 {base}, {row}"), col))
                f.emit(f"store float {literal}, {pointer}, align 4")

            self._simdgroup_barrier()
            self._scratch_elements(write)
            self._simdgroup_barrier()
            block = SimdgroupMatrix(f, F32, stmt.span).load(shared, base, "0", stride)
        for local in kept.names:
            f.store(local, block)

    def _store_kept(self, stmt: TileStore, kept: Accumulators, guard: Guard) -> None:
        """`tensor[slices] = var` for a variable in simdgroup accumulators.
        A block that lies whole inside the tensor and the variable's box, in a tensor with unit stride along its
        columns, is stored by the unit straight to the tensor. Any other block passes through the simdgroup's scratch
        block, from which each lane stores the two elements it holds, when they are valid and inside the tensor. A
        kernel with a failure state stores every block through the scratch, since a failed lane must store nothing."""
        f, var = self.function, stmt.value
        assert isinstance(var, Var), "simdgroup accumulators keep a tile variable"
        unit = SimdgroupMatrix(f, F32, stmt.span)
        shared, base, stride = self._scratch(stmt.span)
        box = self.boxes.box(var) if var.name in self.boxes.masked else None
        row_axis, col_axis = (axis for axis, sl in enumerate(stmt.slices) if not sl.squeeze)

        def through_scratch(local: str, row: str, col: str) -> None:
            def write(r: str, c: str) -> None:
                pointer = self._shared("float", shared.pointer(f.compute(f"add i64 {base}, {r}"), c))
                idx = (f.compute(f"add i64 {row}, {r}"), f.compute(f"add i64 {col}, {c}"))
                value = f.compute(f"load float, {pointer}, align 4")
                valid = TRUE if box is None else self.boxes.holds(box, idx)
                self._write(stmt, idx, Element(value, valid), TRUE, guard)

            self._simdgroup_barrier()
            unit.store(f.load(local), shared, base, "0", stride)
            self._simdgroup_barrier()
            self._scratch_elements(write)

        def whole(row: str, col: str) -> str:
            last = tuple(f.compute(f"add i64 {first}, {BLOCK - 1}") for first in (row, col))
            corners = [
                condition for idx in ((row, col), last) for condition in self._cells(stmt.tensor, stmt.slices, idx)[1]
            ]
            inside = [] if box is None else [self.boxes.holds(box, idx) for idx in ((row, col), last)]
            unit_stride = f.compute(f"icmp eq i64 {Memory.stride(stmt.tensor, col_axis)}, 1")
            return self._all((*corners, *inside, unit_stride))

        def direct(local: str, row: str, col: str) -> None:
            cells, _ = self._cells(stmt.tensor, stmt.slices, (row, col))
            pointer = self.scalars.memory.address(stmt.tensor, cells, stmt.span)
            unit.store_device(f.load(local), pointer, Memory.stride(stmt.tensor, row_axis))

        for local, (row, col) in zip(kept.names, kept.origins(self._lane_in_warp()[1]), strict=True):
            if self.failure is not None:
                through_scratch(local, row, col)
            else:
                self._choose(
                    whole(row, col),
                    lambda local=local, row=row, col=col: direct(local, row, col),
                    lambda local=local, row=row, col=col: through_scratch(local, row, col),
                )

    def _kept_product(self, stmt: Accumulate, kept: Accumulators) -> None:
        """`acc += lhs @ rhs` in the simdgroup accumulators of `acc`.
        Each step of 8 along k loads the blocks of the operands that the simdgroup's accumulators read, each block
        once, and multiply-accumulates them. No lane reads another simdgroup's blocks, so the loop needs no barrier of
        its own."""
        function, span = self.function, stmt.span
        lhs, rhs = self._product_tile(stmt.lhs), self._product_tile(stmt.rhs)
        left, right = self._row_stride(lhs, stmt.lhs), self._row_stride(rhs, stmt.rhs)
        unit = SimdgroupMatrix(function, stmt.lhs.dtype, span)
        origins = kept.origins(self._lane_in_warp()[1])

        def depth(index: str) -> None:
            k = function.compute(f"mul i64 {index}, {BLOCK}")
            rows: dict[str, str] = {}
            cols: dict[str, str] = {}
            for local, (row, col) in zip(kept.names, origins, strict=True):
                if row not in rows:
                    rows[row] = unit.load(lhs, row, k, left)
                if col not in cols:
                    cols[col] = unit.load(rhs, k, col, right)
                function.store(local, unit.multiply_accumulate(rows[row], cols[col], function.load(local)))

        self._counted(stmt.lhs.shape[1] // BLOCK, depth)

    def _frame(self, expr: Expr) -> Layout | Fragment | None:
        """The register frame of `expr` when each lane computes its own elements of it in place, else None: the lane
        then runs the registers of the tile's layout, and holds only the elements of those registers. An accumulator
        that the plan keeps in matrix fragments runs the registers of its fragment instead."""
        if not isinstance(tile := expr.type, TileType):
            return None
        if isinstance(expr, Var) and expr.name in self.products.fragments:
            m, n = tile.shape
            return Fragment(shape=(m, n), warps=self.lanes // warp_lanes(self.function))
        if in_place(expr, self.distributed):
            return lane_map(tile.layout, tile.shape, self.lanes)
        return None

    def _elements(
        self, shape: tuple[int, ...], frame: Layout | Fragment | None, body: Callable[[tuple[str, ...], str, str], None]
    ) -> None:
        """Runs `body` with the coordinates of each element, the slot that keeps it, and the i1 that says the lane holds
        the element. A replicated tile runs over every element at its row-major slot. A distributed one runs over the
        registers of `frame`: the coordinates are clamped into the tile, so every lane computes its element in bounds
        and reaches any collective inside it, and a padding register is not inside."""
        outer = self._register, self._frame_layout
        if frame is None:
            self._register, self._frame_layout = None, None
            self.loops(shape, lambda idx: body(idx, self._linear(shape, idx), TRUE))
            self._register, self._frame_layout = outer
            return
        f, lane = self.function, self._lane()
        distribution = (
            FragmentDistribution(f, lane, frame) if isinstance(frame, Fragment) else Distribution(f, lane, frame)
        )

        def register_body(register: str) -> None:
            raw = distribution.position(register)
            inside = f.compute(f"icmp ult i64 {raw}, {frame.elements}")
            position = f.compute(f"select i1 {inside}, i64 {raw}, i64 {frame.elements - 1}")
            self._register, self._frame_layout = register, frame
            coordinates = distribution.unravel(position)
            if self.failure is not None and isinstance(frame, Layout):
                self.failure.in_element(frame, register, lambda: body(coordinates, register, inside))
            else:
                body(coordinates, register, inside)

        f.counted(frame.registers, register_body)
        self._register, self._frame_layout = outer

    def accumulate(self, stmt: Accumulate) -> None:
        """`acc += lhs @ rhs`. Each operand is staged whole, masked where invalid, so each lane reads it from the stage,
        unless it is a copy ring's, which every lane reads from its ring slot. The product takes the route `Products`
        plans for it. On the matrix unit, an accumulator in fragments takes the products in its own registers, or in its
        simdgroup accumulators where the unit holds blocks, and any other accumulator adds a product tile to the
        elements its lanes hold. Any other product folds each element in k order, one fused multiply-add per product in
        float32. The product's box says which elements it has: a row of the left operand and a column of the right one
        that each hold a valid lane over k. It is computed after the staging and the product tile, whose barriers no
        value crosses on a target that resumes its lanes."""
        if mentions(stmt.lhs, stmt.acc.name) or mentions(stmt.rhs, stmt.acc.name):
            raise TargetError("an accumulate", TARGET, SELF_READ, SELF_READ_INSTEAD, span=stmt.span)
        tile = stmt.acc.type
        if not isinstance(tile, TileType):
            raise TargetError(
                f"the variable {stmt.acc.name}",
                TARGET,
                NODE_OPEN,
                "accumulate with `+=` on a tile of the same shape, which this target lowers",
                span=stmt.span,
            )
        plan = self.products.plans[id(stmt)]
        self._stages, self._moved, self._flags = {}, {}, {}
        self._stage_operands(stmt)
        if (kept := self._accumulators(stmt.acc)) is not None:
            assert plan.route == ROUTE_MMA, "an accumulator in fragments takes only the matrix unit's products"
            self._kept_product(stmt, kept)
        elif isinstance(frame := self._frame(stmt.acc), Fragment):
            assert plan.route == ROUTE_MMA, "an accumulator in fragments takes only the matrix unit's products"
            self._fragment_product(stmt, tile, frame)
        elif plan.route == ROUTE_MMA:
            if self.function.dialect.simdgroup_matrix:
                product = self._simdgroup_product(stmt, tile)
            else:
                product = self._matrix_product(stmt, tile)
            added = self.boxes.product(stmt.lhs, stmt.rhs)

            def element(idx: tuple[str, ...], slot: str, inside: str) -> None:
                self._add_product(stmt, idx, slot, product, self._all((self.boxes.holds(added, idx), inside)))

            self._elements(tile.shape, frame, element)
        else:
            folded = self.boxes.product(stmt.lhs, stmt.rhs)

            def fold(idx: tuple[str, ...], slot: str, inside: str) -> None:
                self._fold_product(stmt, idx, slot, self._all((self.boxes.holds(folded, idx), inside)))

            self._elements(tile.shape, frame, fold)
        if stmt.acc.name in self.boxes.masked:
            self.boxes.accumulate(stmt.acc, self.boxes.product(stmt.lhs, stmt.rhs))

    def _stage_operands(self, stmt: Accumulate) -> None:
        """Stages the operands of the product of `stmt` between one pair of barriers.
        An operand that takes no stage is left out (`_prepare_product`), and an operand that is both sides of the
        product is staged once."""
        staged = [(operand, self._prepare_product(operand)) for operand in (stmt.lhs, stmt.rhs)]
        if not any(tile is not None for _, tile in staged):
            return
        self.function.barrier()
        for operand, tile in staged:
            if tile is not None and stage_key(operand) not in self._stages:
                self._fill_stage(operand, self._declare_stage(operand, tile, masked=True), masked=True)
        self.function.barrier()

    def _matrix_product(self, stmt: Accumulate, tile: TileType) -> SharedAddress:
        """Prints the product tile of `stmt` in block-shared memory. The warps share its 16x8 blocks, and a warp
        computes each block it takes from zero C fragments, then stores its fragments into the tile. One barrier
        follows, so every lane reads the finished tile."""
        f, span = self.function, stmt.span
        m, n = tile.shape
        layout, size = plane((m, n), F32.storage_bytes)
        symbol = f"@{f.generated('product')}"
        declare = self._reserve(size, f"staging the product of {m}x{n}", span)
        declare(symbol, "i8", size, SHARED_ALIGNMENT, 1)
        product = SharedAddress(f, symbol, layout, self.arrays)
        lhs, rhs = self._product_tile(stmt.lhs), self._product_tile(stmt.rhs)
        unit = MMAProduct(f, stmt.lhs.dtype, span)
        fragment = Fragment(shape=(m, n), warps=self.lanes // warp_lanes(self.function))
        lane, warp = self._lane_in_warp()
        zero = ("0.0",) * 4

        def block(step: str) -> None:
            row0, col0 = block_origin(f, fragment, warp, step)
            values = self._warp_block(unit, lhs, rhs, lane, row0, col0, stmt.lhs.shape[1], zero)
            unit.store_c(product, lane, row0, col0, values)

        self._counted(fragment.per_warp, block)
        f.barrier()
        return product

    def _simdgroup_product(self, stmt: Accumulate, tile: TileType) -> SharedAddress:
        """Prints the product tile of `stmt` through simdgroup matrices, as `_matrix_product` does through mma.sync.
        Each warp computes the 16 by 8 blocks it takes as two 8x8 float32 accumulators: each k step of 16 loads two
        blocks of the right operand and four of the left, and multiply-accumulates them. The accumulators are stored
        into the product tile, and one barrier orders the tile before any lane reads it."""
        f, span = self.function, stmt.span
        m, n = tile.shape
        layout, size = plane((m, n), F32.storage_bytes)
        symbol = f"@{f.generated('product')}"
        declare = self._reserve(size, f"staging the product of {m}x{n}", span)
        declare(symbol, "i8", size, SHARED_ALIGNMENT, 1)
        product = SharedAddress(f, symbol, layout, self.arrays)
        lhs, rhs = self._product_tile(stmt.lhs), self._product_tile(stmt.rhs)
        left, right = self._row_stride(lhs, stmt.lhs), self._row_stride(rhs, stmt.rhs)
        out = layout.swizzle.row_stride // F32.storage_bytes
        unit = SimdgroupMatrix(f, stmt.lhs.dtype, span)
        fragment = Fragment(shape=(m, n), warps=self.lanes // WARP_LANES)
        _, warp = self._lane_in_warp()

        def block(step: str) -> None:
            row0, col0 = block_origin(f, fragment, warp, step)
            accumulators = (f.generated("simd.acc"), f.generated("simd.acc"))
            for name in accumulators:
                f.local(name, "<64 x float>")
                f.store(name, ZERO)

            def depth(index: str) -> None:
                k0 = f.compute(f"mul i64 {index}, {MMA_DEPTH}")
                for kk in range(MMA_DEPTH // BLOCK):
                    k = f.compute(f"add i64 {k0}, {kk * BLOCK}")
                    b = unit.load(rhs, k, col0, right)
                    for r, name in enumerate(accumulators):
                        a = unit.load(lhs, f.compute(f"add i64 {row0}, {r * BLOCK}"), k, left)
                        f.store(name, unit.multiply_accumulate(a, b, f.load(name)))

            self._counted(stmt.lhs.shape[1] // MMA_DEPTH, depth)
            for r, name in enumerate(accumulators):
                unit.store(f.load(name), product, f.compute(f"add i64 {row0}, {r * BLOCK}"), col0, out)

        self._counted(fragment.per_warp, block)
        f.barrier()
        return product

    def _row_stride(self, address: TileAddress, operand: Expr) -> int:
        """The row length in elements of a staged operand, which a simdgroup load reads at one constant stride. Only a
        padded stage has one: an XOR-swizzled layout, or a copy ring's slot, is refused by name."""
        if not isinstance(address, SharedAddress) or address.layout.swizzle.bits:
            raise TargetError(
                "a product operand that a simdgroup matrix reads",
                TARGET,
                "a simdgroup load reads each row at a constant stride, and this operand is not a padded staged tile",
                "stage the operand, which pads its rows, or use a dot whose operands are staged",
                span=operand.span,
            )
        return address.layout.swizzle.row_stride // operand.dtype.storage_bytes

    def _product_tile(self, operand: Expr) -> TileAddress:
        """The tile that a matrix unit reads the blocks of a product operand from: its copy ring slot, or its stage."""
        if isinstance(operand, RingRead):
            return _RingTile(self, self._rings[operand.buffer.path[-1]], operand.stage, operand.span)
        stage = self._stages[stage_key(operand)]
        return SharedAddress(self.function, stage.values, stage.layout, self.arrays)

    def _lane_in_warp(self) -> tuple[str, str]:
        """The lane of this thread within its warp, and its warp, as i64 operands."""
        rank = self._lane()
        return self.function.compute(f"and i64 {rank}, {warp_lanes(self.function) - 1}"), self.function.compute(
            f"lshr i64 {rank}, {warp_shift(self.function)}"
        )

    def _warp_block(
        self,
        unit: MMAProduct,
        lhs: TileAddress,
        rhs: TileAddress,
        lane: str,
        row0: str,
        col0: str,
        k: int,
        init: tuple[str, ...],
    ) -> tuple[str, ...]:
        """One 16x8 block of a product, from the four f32 registers `init` of `lane`: each k step loads its A and B
        blocks by ldmatrix and multiplies them by mma. Returns the four registers after the last step."""
        f = self.function
        names = tuple(f.generated("mma.c") for _ in range(4))
        for name, start in zip(names, init, strict=True):
            f.local(name, "float")
            f.store(name, start)

        def step(index: str) -> None:
            depth = f.compute(f"mul i64 {index}, {MMA_DEPTH}")
            a = unit.load_a(lhs, lane, row0, depth)
            b = unit.load_b(rhs, lane, depth, col0, transposed=True)
            updated = unit.multiply(a, b, tuple(f.load(name) for name in names))
            for name, result in zip(names, updated, strict=True):
                f.store(name, result)

        self._counted(k // MMA_DEPTH, step)
        return tuple(f.load(name) for name in names)

    def _fragment_product(self, stmt: Accumulate, tile: TileType, frame: Fragment) -> None:
        """`acc += lhs @ rhs` in the accumulator's own registers. Each warp runs the blocks it owns: the four registers
        of each block in a lane start from the accumulator's values, the k loop adds the products into them, and they
        are stored back into the same registers. No lane reads another lane's registers, so the loop needs no barrier of
        its own. The validity of each element is then the fold's rule, read from the product's box."""
        f, span, name = self.function, stmt.span, stmt.acc.name
        lhs, rhs = self._product_tile(stmt.lhs), self._product_tile(stmt.rhs)
        unit = MMAProduct(f, stmt.lhs.dtype, span)
        lane, warp = self._lane_in_warp()
        element = str(ScalarType.of(F32, span))

        def block(step: str) -> None:
            row0, col0 = block_origin(f, frame, warp, step)
            base = f.compute(f"mul i64 {step}, 4")
            slots = tuple(f.compute(f"add i64 {base}, {register}") for register in range(4))
            current = tuple(self._held(name, slot) for slot in slots)
            updated = self._warp_block(unit, lhs, rhs, lane, row0, col0, stmt.lhs.shape[1], current)
            for slot, result in zip(slots, updated, strict=True):
                self._store_local(name, element, _alignment(F32), slot, result)

        self._counted(frame.per_warp, block)
        box = self.boxes.product(stmt.lhs, stmt.rhs)

        def keep_valid(idx: tuple[str, ...], slot: str, inside: str) -> None:
            valid = self._all((self.element(stmt.acc, idx).valid, self.boxes.holds(box, idx), inside))
            self._store_local(f"{name}.valid", VALID, 1, slot, valid)

        self._elements(tile.shape, frame, keep_valid)

    def _held(self, name: str, slot: str) -> str:
        """The f32 value in register `slot` of the local array `name`."""
        f, element = self.function, ScalarType.of(F32)
        return f.compute(f"load {element}, {f.element(name, element, slot)}, align {_alignment(F32)}")

    def _add_product(
        self, stmt: Accumulate, idx: tuple[str, ...], slot: str, product: SharedAddress, held: str
    ) -> None:
        """One element of the accumulator, kept in `slot`: the element plus the product tile's at `idx`.
        `held` says this lane holds the element and the product has it, which the matrix unit does not compute and the
        product's box gives."""
        f, span = self.function, stmt.span
        current = self.element(stmt.acc, idx)
        row, col = self._cell(stmt.acc.shape, idx)
        pointer = self._shared(str(ScalarType.of(F32, span)), product.pointer(row, col))
        product_value = f.compute(f"load {ScalarType.of(F32, span)}, {pointer}, align 4")
        total = self.scalars.binary(Op.ADD, F32, current.value, product_value, span)
        self._store_product(stmt, slot, total, self._all((current.valid, held)))

    def _fold_product(self, stmt: Accumulate, idx: tuple[str, ...], slot: str, held: str) -> None:
        """One element of the accumulator, kept in `slot`, folded over k.
        Its running sum starts at its value and each product adds its operands, an invalid lane counting as zero. The
        element stays valid while `held` says this lane holds it and the product has it."""
        span, acc = stmt.span, stmt.acc.dtype
        current = self.element(stmt.acc, idx)
        total = self.function.label("product.sum")
        self.function.local(total, str(ScalarType.of(acc, span)))
        self.function.store(total, current.value)

        def product(k: str) -> None:
            left, right = self._product_reads(stmt, idx, k)
            a = self._product_operand(stmt.lhs.dtype, left, acc, span)
            b = self._product_operand(stmt.rhs.dtype, right, acc, span)
            self.function.store(total, self._multiply_add(acc, a, b, self.function.load(total), span))

        self._counted(stmt.lhs.shape[1], product)
        self._store_product(stmt, slot, self.function.load(total), self._all((current.valid, held)))

    def _multiply_add(self, acc: Dtype, a: str, b: str, total: str, span: Span | None) -> str:
        """`a * b + total` in the accumulator's type: a fused multiply-add for floats, and for integers a multiply then
        an add, both wrapping as the integer arithmetic rule says."""
        if acc.is_int:
            return self.scalars.binary(Op.ADD, acc, self.scalars.binary(Op.MUL, acc, a, b, span), total, span)
        return self.scalars.math(Fn.FMA, acc, (a, b, total), span)

    def _product_reads(self, stmt: Accumulate, idx: tuple[str, ...], k: str) -> tuple[Element, Element]:
        """The element of the left operand in row `idx[0]` and of the right operand in column `idx[1]` at depth `k`."""
        return self._read(stmt.lhs, (idx[0], k), own=False), self._read(stmt.rhs, (k, idx[1]), own=False)

    def _store_product(self, stmt: Accumulate, slot: str, value: str, valid: str) -> None:
        """Stores an accumulator element and its validity in `slot`."""
        name, acc = stmt.acc.name, stmt.acc.dtype
        self._store_local(name, str(ScalarType.of(acc, stmt.span)), _alignment(acc), slot, value)
        self._store_local(f"{name}.valid", VALID, 1, slot, valid)

    def _product_operand(self, dtype: Dtype, operand: Element, acc: Dtype, span: Span | None) -> str:
        """An operand of a product as the accumulator's dtype: f16 and bf16 widen losslessly into float32, and an
        invalid lane reads as zero."""
        return self.scalars.convert(dtype, acc, self._masked(operand, dtype, span), span)

    def _masked(self, element: Element, dtype: Dtype, span: Span | None) -> str:
        """The value of an element, or zero where its lane is invalid. A product reads its operands masked, since the
        matrix unit ignores validity and the fma fold reads zero there."""
        if element.valid == TRUE:
            return element.value
        return self.scalars.select(dtype, element.valid, element.value, Literal.of(0, dtype, span), span)

    def element(self, expr: Expr, idx: tuple[str, ...]) -> Element:
        """The element of `expr` at `idx`. An operand that is not a tile is the same at every index and always valid."""
        if not isinstance(expr.type, TileType):
            return Element(self.scalars.value(expr), TRUE)
        match expr:
            case Fill(space=Space.SHARED) if stage_key(expr) in self._stages:
                return self._staged_read(self._stages[stage_key(expr)], idx)
            case Fill(value=constant):
                return Element(Literal.of(constant.value, expr.dtype, expr.span), TRUE)
            case Var(name=name) if name in self._blocks:
                return self._blocks[name](idx)
            case Var(name=name) if name in self._bound:
                return self._bound[name]
            case Var(name=name):
                return self._read_local(name, expr.type, idx)
            case Local(name=name, value=value, body=body):
                bound, self._bound = self._bound, {**self._bound, name: self.element(value, idx)}
                result = self.element(body, idx)
                self._bound = bound
                return result
            case RingRead(buffer=buffer, stage=stage):
                return self._load(expr.tensor, expr.slices, idx, expr.span, self._rings[buffer.path[-1]], stage)
            case TileLoad() if expr in self._wide:
                return Element(self._wide[expr], TRUE)
            case TileLoad(tensor=tensor, slices=slices):
                return self._load(tensor, slices, idx, expr.span)
            case Binary(op=op, lhs=lhs, rhs=rhs):
                dtype = rhs.dtype if lhs.dtype.is_py else lhs.dtype
                left, right = self._operand(lhs, expr, idx, dtype), self._operand(rhs, expr, idx, dtype)
                if (amount := constant_count(op, rhs, dtype)) is not None:
                    result = self.scalars.constant_shift(op, dtype, left.value, amount, expr.span)
                else:
                    result = self.scalars.binary(op, dtype, left.value, right.value, expr.span)
                return Element(result, self._all((left.valid, right.valid)))
            case Unary(op=op, operand=operand):
                inner = self._operand(operand, expr, idx, expr.dtype)
                return Element(self.scalars.unary(op, expr.dtype, inner.value, expr.span), inner.valid)
            case Truncate(operand=operand):
                inner = self._operand(operand, expr, idx, operand.dtype)
                return Element(self.scalars.truncate(operand.dtype, expr.dtype, inner.value, expr.span), inner.valid)
            case Bitcast(operand=operand):
                inner = self._operand(operand, expr, idx, operand.dtype)
                return Element(self.scalars.bitcast(operand.dtype, expr.dtype, inner.value, expr.span), inner.valid)
            case Cast(operand=operand):
                inner = self._operand(operand, expr, idx, operand.dtype)
                return Element(self.scalars.convert(operand.dtype, expr.dtype, inner.value, expr.span), inner.valid)
            case Select(cond=cond, then=then, orelse=orelse):
                parts = [self._operand(part, expr, idx, expr.dtype) for part in (cond, then, orelse)]
                cond_part, then_part, orelse_part = parts
                chosen = self.scalars.select(expr.dtype, cond_part.value, then_part.value, orelse_part.value, expr.span)
                return Element(chosen, self._all(part.valid for part in parts))
            case Math(fn=fn, args=args):
                parts = [self._operand(arg, expr, idx, expr.dtype) for arg in args]
                result = self.scalars.math(fn, expr.dtype, tuple(part.value for part in parts), expr.span)
                return Element(result, self._all(part.valid for part in parts))
            case Intrinsic(name=name, args=args) if name.startswith((LIBM_PREFIX, "header.", "fast.")):
                parts = [self._operand(arg, expr, idx, expr.dtype) for arg in args]
                result = self.scalars.native(name, expr.dtype, tuple(part.value for part in parts), expr.span)
                return Element(result, self._all(part.valid for part in parts))
            case Intrinsic(name=name, args=args) if name.startswith(TABLE_PREFIX):
                parts = [self._operand(arg, expr, idx, arg.dtype) for arg in args]
                result = Tables(self.function).value(expr, tuple(part.value for part in parts))
                return Element(result, self._all(part.valid for part in parts))
            case Arange(axis=axis, start=start):
                index = self.scalars.truncate(sint(64), expr.dtype, idx[axis], expr.span)
                return Element(
                    self.scalars.binary(Op.WADD, expr.dtype, self.scalars.operand(start, expr.dtype), index, expr.span),
                    TRUE,
                )
            case Transpose(operand=operand):
                return self._read(operand, (idx[1], idx[0]), own=False)
            case Reduce() if self._blocks:
                return self._block_reduce(expr, idx)
            case Reduce() | Blocked() if id(expr) in self._tables:
                return self._read_local(self._tables[id(expr)], expr.type, idx)
            case Reduce():
                return self._reduce(expr, idx)
            case Blocked():
                return self._blocked(expr, idx)
            case Conv():
                return self._conv(expr, idx)
            case Pad():
                return self._pad(expr, idx)
            case Reshape(operand=operand):
                coords = self._unravel(self._linear(expr.shape, idx), operand.shape)
                return Element(self._read(operand, coords, own=False).value, self.function.load(self._flags[id(expr)]))
            case Unfold(operand=operand, size=size, step=step):
                *lead, window, within = idx
                start = self.function.compute(f"mul i64 {window}, {step}")
                value = self._read(operand, (*lead, self.function.compute(f"add i64 {start}, {within}")), own=False)
                reach = (self.function.compute(f"add i64 {start}, {offset}") for offset in range(size))
                valid = self._all(self._read(operand, (*lead, index), own=False).valid for index in reach)
                return Element(value.value, valid)
            case Repeat(operand=operand, factors=factors):
                coords = tuple(
                    index if factor == 1 else self.function.compute(f"udiv i64 {index}, {factor}")
                    for index, factor in zip(idx, factors, strict=True)
                )
                return self._read(operand, coords, own=False)
            case Relayout() | FromFragment() if stage_key(expr) in self._stages:
                return self._staged_read(self._stages[stage_key(expr)], idx)
            case Relayout(layout=layout) | FromFragment(layout=layout) if (
                id(expr) in self._moved and layout == self._frame_layout
            ):
                return self._read_moved(expr)
            case Relayout() | FromFragment():
                raise TargetError(type(expr).__name__, TARGET, HELD_OPEN, HELD_INSTEAD, span=expr.span)
            case _:
                raise TargetError(
                    type(expr).__name__,
                    TARGET,
                    NODE_OPEN,
                    "write the tile expression with the elementwise operators and reductions, which this target lowers",
                    span=expr.span,
                )

    def _tabulate(self, expr: Expr) -> None:
        """Computes, before the loops that read it, every tabled reduction under `expr`, operands first. Each output
        is a collective that every lane runs, and the tree gives the same total in every lane, so each lane keeps
        the whole table and the loops read it at their coordinates. A shape-keeping block is not tabled, since its
        collective is per element, and a `Local` is left to the element path that binds its names."""
        if isinstance(expr, Local):
            self._tabulate_lanes(expr)
            return
        for child in children(expr):
            self._tabulate(child)
        if isinstance(expr, Relayout | FromFragment):
            self._materialize(expr)
            return
        if isinstance(expr, Reshape):
            self._reshape_flag(expr)
            return
        tile = expr.type
        if not _tabled(expr) or not isinstance(tile, TileType) or 0 in tile.shape or id(expr) in self._tables:
            return
        name, count = self.function.generated("table"), _count(tile.shape)
        self.function.array(name, ScalarType.of(tile.dtype, expr.span), count)
        self.function.array(f"{name}.valid", VALID, count)
        self._tables[id(expr)] = name
        self.loops(tile.shape, lambda idx: self._fill_table(expr, name, tile, idx))

    def _fill_table(self, expr: Reduce | Blocked, name: str, tile: TileType, idx: tuple[str, ...]) -> None:
        """Stores the output of a tabled reduction at `idx` in its table, at the row-major position of `idx`."""
        element = self._reduce(expr, idx) if isinstance(expr, Reduce) else self._blocked(expr, idx)
        linear = self._linear(tile.shape, idx)
        self._store_local(name, ScalarType.of(tile.dtype, expr.span), _alignment(tile.dtype), linear, element.value)
        self._store_local(f"{name}.valid", VALID, 1, linear, element.valid)

    def _pad(self, expr: Pad, idx: tuple[str, ...]) -> Element:
        """The lane of the padded tile at `idx`: the operand's element at the lane less `before` where that lies inside
        the operand, and the fill elsewhere. Every lane reads the operand at the
        nearest cell inside it, so a lane outside the operand still takes part in the collectives the operand holds, and
        the choice is a select rather than a branch around them."""
        span, dtype = expr.span, expr.dtype
        fill = Literal.of(expr.fill, dtype, span)
        if 0 in expr.operand.shape:  # an empty operand has no element to read, so every lane takes the fill
            return Element(fill, TRUE)
        cells, inside = [], []
        for index, extent in zip(idx, expr.operand.shape, strict=True):
            cell = self.function.compute(f"sub i64 {index}, {expr.before}")
            within = self.function.compute(f"icmp ult i64 {cell}, {extent}")
            cells.append(self.function.compute(f"select i1 {within}, i64 {cell}, i64 0"))
            inside.append(within)
        inner = self._read(expr.operand, tuple(cells), own=False)
        present = self._all((*inside, inner.valid))
        return Element(self.scalars.select(dtype, present, inner.value, fill, span), TRUE)

    def _tabulate_lanes(self, expr: Expr) -> None:
        """Materializes the relayouts, fragments and reshapes under a `Local`, which `_tabulate` leaves to the element
        path. Each is a collective that every lane reaches before the element loops, so it is computed here, operands
        first."""
        for child in children(expr):
            self._tabulate_lanes(child)
        if isinstance(expr, Relayout | FromFragment):
            self._materialize(expr)
        elif isinstance(expr, Reshape):
            self._reshape_flag(expr)

    def _materialize(self, expr: Relayout | FromFragment) -> None:
        """Holds, before the loops that read it, this lane's registers of a relayout or fragment, once per statement. A
        warp layout covers the warp's lanes, so the block must have that many threads."""
        if id(expr) in self._moved:
            return
        self._refuse_one_lane_warp(expr.layout, expr.span)
        if expr.layout.lanes != self.lanes:
            raise TargetError(
                f"the layout of {expr.shape} {expr.dtype}",
                TARGET,
                f"its layout covers the warp's {expr.layout.lanes} lanes, and this block has {self.lanes} threads",
                f"launch the kernel with {expr.layout.lanes} threads",
                span=expr.span,
            )
        if isinstance(expr, Relayout):
            self._exchange(expr)
        else:
            self._gather(expr)

    def _refuse_one_lane_warp(self, layout: Layout, span: Span | None) -> None:
        """Refuses a layout over more lanes than a one-lane warp has: that warp holds no row of lanes to scan, so what
        the capture builds for `cumsum()` over the warp's lanes would read and write the one lane's own registers only,
        and its sums would be wrong with no error."""
        warp = warp_lanes(self.function)
        if warp == 1 and layout.lanes > 1:
            raise TargetError(
                "`cumsum()`",
                "a one-lane warp target",
                f"{self.target.arch} has {warp}-lane warps, and its registers hold no {layout.lanes}-lane row to scan",
                f"reduce the tile on the host, or launch on a target with {layout.lanes}-lane warps",
                span=span,
            )

    def _exchange(self, expr: Relayout) -> None:
        """Moves the elements of `expr` from the lanes of its source layout to those of its target through shared
        memory, with `Exchange` placing the barriers. Each lane first computes its source registers from the operand,
        which the layout reads at any coordinates, then holds its target registers. Validity moves with the values."""
        self._prepare(expr.operand, False)
        self._tabulate(expr.operand)
        dtype, source, target = expr.dtype, expr.source, expr.layout
        element, align = str(ScalarType.of(dtype, expr.span)), _alignment(dtype)
        values, moved = self.function.generated("relayout.source"), self.function.generated("relayout.target")
        self.function.array(values, element, source.registers)
        self.function.array(f"{values}.valid", VALID, source.registers)
        self.function.array(moved, element, target.registers)
        self.function.array(f"{moved}.valid", VALID, target.registers)
        symbol = f"@{self.function.generated('exchange')}"
        exchange = Exchange(
            self.function, self._lane(), symbol, exchange_layout(source, target, align), source, target, self.arrays
        )
        declare = self._reserve(exchange.bytes, f"a relayout of {expr.shape} {dtype}", expr.span)
        declare(symbol, "i8", exchange.bytes, SHARED_ALIGNMENT, 1)

        def fill(idx: tuple[str, ...], register: str, _inside: str) -> None:
            operand = self._read(expr.operand, idx, own=False)
            self._store_local(values, element, align, register, operand.value)
            self._store_local(f"{values}.valid", VALID, 1, register, operand.valid)

        self._elements(expr.shape, source, fill)
        exchange.relayout(values, moved, element, align)
        exchange.relayout(f"{values}.valid", f"{moved}.valid", VALID, 1)
        self._moved[id(expr)] = moved

    def _gather(self, expr: FromFragment) -> None:
        """Holds the values of a fragment in this lane's registers. Each item is computed in straight-line code that
        every lane runs, and kept in the register it fills, so a read at the lane's own registers needs no exchange."""
        element = str(ScalarType.of(expr.dtype, expr.span))
        name = self.function.generated("fragment")
        self.function.array(name, element, expr.layout.registers)
        for register, item in enumerate(expr.values):
            self._store_local(name, element, _alignment(expr.dtype), str(register), self.scalars.value(item))
        self._moved[id(expr)] = name

    def _stage_held(self, expr: Relayout | FromFragment) -> None:
        """Stages a relayout or a fragment that its reader takes at other coordinates, so the reader loads each element
        from shared memory, as it does a gathered operand."""
        tile = expr.type
        assert isinstance(tile, TileType), "a relayout or a fragment is a tile"
        self._tabulate(expr)
        self._stage(expr, tile)

    def _read_moved(self, expr: Relayout | FromFragment) -> Element:
        """This lane's element in the register `_register` of the frame, a relayout or fragment held in that frame."""
        if self._register is None:
            raise RuntimeError(f"the held tile of {expr.shape} is read outside the register frame that holds it")
        name, slot = self._moved[id(expr)], self._register
        element = ScalarType.of(expr.dtype)
        loaded = self.function.compute(
            f"load {element}, {self.function.element(name, element, slot)}, align {_alignment(expr.dtype)}"
        )
        if isinstance(expr, FromFragment):
            return Element(loaded, TRUE)
        valid = self.function.element(f"{name}.valid", VALID, slot)
        return Element(loaded, self.function.compute(f"load {VALID}, {valid}, align 1"))

    def fragment_read(self, expr: FragmentRead) -> str:
        """The register `expr.register` of the fragment of its tile under its layout, as this lane reads it: the tile at
        the coordinates of this lane's own (lane, register), in that register's frame. A relayout or fragment held in
        that frame is then the register itself, and any other tile is read at those coordinates. A gathered operand
        under the tile, such as the operand of a transpose, is read at other coordinates, so it is staged first: a
        scalar read does not go through the statement preparation that stages it."""
        self._refuse_one_lane_warp(expr.layout, expr.span)
        if not isinstance(expr.tile, Relayout | FromFragment):
            self._prepare(expr.tile, False)
        self._tabulate(expr.tile)
        coordinates = Distribution(self.function, self._lane(), expr.layout).coordinates(expr.register)
        outer = self._register, self._frame_layout
        self._register, self._frame_layout = str(expr.register), expr.layout
        value = self.element(expr.tile, coordinates).value
        self._register, self._frame_layout = outer
        return value

    def _reshape_flag(self, expr: Reshape) -> None:
        """Computes, before the loops that read it, whether every lane of the operand is valid: a reshape is valid
        where all of them are, so one i1 gives the validity of every element of it."""
        if id(expr) in self._flags:
            return
        flag = self.function.generated("reshape.valid")
        self.function.local(flag, VALID)
        self.function.store(flag, TRUE)
        self._flags[id(expr)] = flag

        def check(idx: tuple[str, ...]) -> None:
            valid = self._read(expr.operand, idx, own=False).valid
            if valid != TRUE:
                self.function.store(flag, self._all((self.function.load(flag), valid)))

        self.loops(expr.operand.shape, check)

    def loops(self, shape: tuple[int, ...], body: Callable[[tuple[str, ...]], None]) -> None:
        """Runs `body` once per element of `shape`, with each axis's index as an i64 operand: counted loops, the first
        axis outermost, each counter a local slot so that every block reads the current index."""
        self._axis(shape, (), body)

    def _axis(self, shape: tuple[int, ...], idx: tuple[str, ...], body: Callable[[tuple[str, ...]], None]) -> None:
        if len(idx) == len(shape):
            body(idx)
            return
        self._counted(shape[len(idx)], lambda index: self._axis(shape, (*idx, index), body))

    def _counted(self, extent: int, body: Callable[[str], None]) -> None:
        """Runs `body` with the i64 index 0, 1, ... below `extent`, in order. The counter is a local slot, so every
        block of the body reads the current index."""
        counter = self.function.generated("tile.axis")
        self.function.local(counter, "i64")
        self.function.store(counter, "0")
        head, inside, end = (self.function.label(prefix) for prefix in ("tile.head", "tile.body", "tile.end"))
        self.function.emit(f"br label %{head}")
        self.function.open(head)
        test = self.function.compute(f"icmp slt i64 {self.function.load(counter)}, {extent}")
        self.function.emit(f"br i1 {test}, label %{inside}, label %{end}")
        self.function.open(inside)
        body(self.function.load(counter))
        advanced = self.function.compute(f"add i64 {self.function.load(counter)}, 1")
        self.function.store(counter, advanced)
        with self.function.located_artificial():  # the back-edge of a loop the printer made, which no statement owns
            self.function.emit(f"br label %{head}")
        self.function.open(end)

    def _operand(self, operand: Expr, result: Expr, idx: tuple[str, ...], dtype: Dtype) -> Element:
        """The element of an operand of `result` at `idx`, computed in `dtype`. Operands align on their right, and an
        axis of extent 1 broadcasts, so an operand's index is the result's index on its own axes. A Python literal
        takes the computing dtype, as it does in a scalar operation."""
        if isinstance(operand, Const) and operand.dtype.is_py:
            return Element(Literal.of(operand.value, dtype, operand.span), TRUE)
        if not operand.shape:
            return self.element(operand, ())
        picked = idx[len(result.shape) - len(operand.shape) :]
        broadcast = tuple("0" if extent == 1 else i for extent, i in zip(operand.shape, picked, strict=True))
        return self._read(operand, broadcast, own=operand.shape == result.shape)

    def _load(
        self,
        tensor: TensorRef,
        slices: tuple[SliceExpr, ...],
        idx: tuple[str, ...],
        span: Span | None,
        ring: Ring | None = None,
        stage: int = 0,
    ) -> Element:
        """A tile read: an element inside the tensor is loaded, and one outside it is an invalid lane that reads as
        zero. The load runs only in its own block, so an invalid cell is never touched. A lane that has failed reads
        nothing at all, so its element is zero, as the failure rules state. A read of a copy ring (`ring`, at its
        `stage`) takes the element from the stage the loop has computed, which holds the copy of the same cell."""
        cells, conditions = self._cells(tensor, slices, idx)
        ok = self._all(conditions)
        dtype = Memory.element(tensor, span)
        zero = Literal.of(0, dtype, span)

        def read() -> str:
            taken, missed, merged = (self.function.label(prefix) for prefix in ("tile.load", "tile.miss", "tile.end"))
            self.function.emit(f"br i1 {ok}, label %{taken}, label %{missed}")
            self.function.open(taken)
            if ring is None:
                loaded = self.scalars.memory.read(tensor, cells, span)
            else:
                cell = self._ring_cell(ring, stage, idx, self.function.load(ring.slot))
                loaded = self.scalars.memory.read(ring.buffer, (cell,), span)
            self.function.emit(f"br label %{merged}")
            self.function.open(missed)
            self.function.emit(f"br label %{merged}")
            self.function.open(merged)
            return self.function.compute(
                f"phi {ScalarType.of(dtype, span)} [ {loaded}, %{taken} ], [ {zero}, %{missed} ]"
            )

        if self.failure is None:
            return Element(read(), ok)
        return Element(self.failure.value_unless_failed(str(ScalarType.of(dtype, span)), zero, read), ok)

    def open_ring(self, copies: tuple[CopyIssue, ...], stages: int) -> Ring:
        """Opens the copy ring of a staged loop, whose `copies` are in stage order: its shared buffer, the element
        offset of each copy's stage region, and the local slot that holds the stage of the iteration being computed."""
        buffer = copies[0].buffer
        shapes = tuple(copy.source.shape for copy in copies)
        offsets, stage_elements = ring_layout(shapes, buffer.type.dtype.storage_bytes)
        slot = self.function.generated("ring.slot")
        self.function.local(slot, "i64")
        ring = Ring(
            buffer=buffer, stages=stages, shapes=shapes, offsets=offsets, stage_elements=stage_elements, slot=slot
        )
        self._rings[buffer.path[-1]] = ring
        return ring

    def copy(self, copy: CopyIssue, ring: Ring, slot: str) -> None:
        """Prints one copy into stage `slot` of its ring, with the loop variable already bound to the iteration it
        copies. The lanes take the chunks of the tile in turn. A chunk of the widest cp.async size that fits a row of
        the tile is one copy when its source is contiguous and aligned to that size, four copies of 4 bytes when it is
        aligned to 4, and otherwise each of its elements is loaded and stored."""
        shape, elem = copy.source.shape, copy.source.dtype.storage_bytes
        if 0 in shape:
            return
        width = _chunk_bytes(shape, elem)
        if width is None:
            self._each_lane(_count(shape), lambda q: self._copy_element(copy, ring, slot, self._unravel(q, shape)))
            return
        self._each_lane(_count(shape) // (width // elem), lambda c: self._copy_chunk(copy, ring, slot, c, width))

    def _copy_chunk(self, copy: CopyIssue, ring: Ring, slot: str, chunk: str, width: int) -> None:
        """One chunk of `width` bytes, the `chunk`th of the tile's rows in row-major order, copied into the stage. Its
        elements past the tensor's edge are not read, and the copy zero-fills them, since `size` counts only the bytes
        of the elements inside the tensor. A chunk wholly past the edge has a size of zero and is copied all the same,
        so every slot of the ring is written on every iteration and never holds the bytes of an earlier stage."""
        source, span = copy.source, copy.span
        elem = source.dtype.storage_bytes
        per = width // elem
        per_row = source.shape[-1] // per
        row = self.function.compute(f"udiv i64 {chunk}, {per_row}")
        column = self.function.compute(f"urem i64 {chunk}, {per_row}")
        start = self.function.compute(f"mul i64 {column}, {per}")
        rows = self._unravel(row, source.shape[:-1]) if len(source.shape) > 1 else ()
        lasts = [start if j == 0 else self.function.compute(f"add i64 {start}, {j}") for j in range(per)]
        inside = [self._cells(source.tensor, source.slices, (*rows, last)) for last in lasts]
        valid = [self._all(conditions) for _, conditions in inside]
        count = "0"
        for flag in valid:
            count = self.function.compute(f"add i32 {count}, {self.function.compute(f'zext i1 {flag} to i32')}")
        size = sized(self.function, self.failure, self.function.compute(f"mul i32 {count}, {elem}"))
        cell = self._ring_cell(ring, copy.stage, (*rows, start), slot)
        pointer = self.scalars.memory.address(source.tensor, inside[0][0], span)
        destination = self.scalars.memory.address(ring.buffer, (cell,), span)
        last_axis = max(axis for axis, sl in enumerate(source.slices) if not sl.squeeze)
        assert _nonnegative(source.slices[last_axis].start), NEGATIVE_START
        unit = self.function.compute(f"icmp eq i64 %{llvm_name(qualified(source.tensor.stride(last_axis)))}, 1")

        def plain() -> None:
            for last in lasts:
                self._copy_element(copy, ring, slot, (*rows, last))

        def pieces() -> None:
            self._copy_pieces(copy, ring, cell, pointer, size, width)

        def whole() -> None:
            CopyRing(self.function, ring.stages).copy(destination, pointer, size, width)

        def four() -> None:
            self._choose(self._all((unit, self._aligned(pointer, 4))), pieces, plain)

        fast = self._all((unit, self._aligned(pointer, width)))
        self._choose(fast, whole, four if width > 4 and elem <= 4 else plain)

    def _copy_pieces(self, copy: CopyIssue, ring: Ring, cell: str, pointer: str, size: str, width: int) -> None:
        """A chunk of `width` bytes as copies of 4 bytes, each taking the part of the `size` bytes that falls in it."""
        step = 4 // copy.source.dtype.storage_bytes
        scalar = ScalarType.of(copy.source.dtype, copy.span)
        protocol = CopyRing(self.function, ring.stages)
        for piece in range(width // 4):
            left = self.function.compute(f"sub i32 {size}, {4 * piece}")
            piece_cell = self.function.compute(f"add i64 {cell}, {piece * step}")
            destination = self.scalars.memory.address(ring.buffer, (piece_cell,), copy.span)
            element = self.function.dialect.element_type(GLOBAL_SPACE, str(scalar))
            source = f"{element} {self.function.compute(f'getelementptr {scalar}, {pointer}, i64 {piece * step}')}"
            protocol.copy(destination, source, self._clamp(left), 4)

    def _clamp(self, left: str) -> str:
        """`left` clamped to the range 0 to 4, the bytes that a 4-byte copy reads of a source of `left` bytes."""
        positive = self.function.compute(f"icmp sgt i32 {left}, 0")
        nonnegative = self.function.compute(f"select i1 {positive}, i32 {left}, i32 0")
        short = self.function.compute(f"icmp slt i32 {nonnegative}, 4")
        return self.function.compute(f"select i1 {short}, i32 {nonnegative}, i32 4")

    def _aligned(self, pointer: str, nbytes: int) -> str:
        """Whether the typed pointer `pointer` is aligned to `nbytes`, a power of two."""
        address = self.function.compute(f"ptrtoint {pointer} to i64")
        low = self.function.compute(f"and i64 {address}, {nbytes - 1}")
        return self.function.compute(f"icmp eq i64 {low}, 0")

    def _copy_element(self, copy: CopyIssue, ring: Ring, slot: str, idx: tuple[str, ...]) -> None:
        """Loads one element of the copy's tile, zero outside the tensor, and stores it into the stage."""
        element = self.element(copy.source, idx)
        cell = self._ring_cell(ring, copy.stage, idx, slot)
        self.scalars.memory.write(ring.buffer, (cell,), element.value, copy.span)

    def _ring_cell(self, ring: Ring, stage: int, idx: tuple[str, ...], slot: str) -> str:
        """The element of the ring at position `idx` of the tile of copy `stage`, in the stage `slot`."""
        base = self.function.compute(f"mul i64 {slot}, {ring.stage_elements}")
        offset = self.function.compute(f"add i64 {base}, {ring.offsets[stage]}")
        return self.function.compute(f"add i64 {offset}, {self._linear(ring.shapes[stage], idx)}")

    def _each_lane(self, count: int, body: Callable[[str], None]) -> None:
        """Runs `body` once for each position below `count` that this lane takes: lane t takes t, t + L, and so on for
        the L lanes of the block, in a counted loop over the rounds whose last round is guarded."""
        lane = self._lane()

        def round_(index: str) -> None:
            spread = self.function.compute(f"mul i64 {index}, {self.lanes}")
            position = self.function.compute(f"add i64 {spread}, {lane}")
            inside = self.function.compute(f"icmp ult i64 {position}, {count}")
            self._choose(inside, lambda: body(position), lambda: None)

        self.function.counted(-(-count // self.lanes), round_)

    def _choose(self, cond: str, taken: Callable[[], None], missed: Callable[[], None]) -> None:
        """Runs `taken` in the blocks where the i1 `cond` holds and `missed` where it does not, and continues in one
        block after both."""
        yes, no, end = (self.function.label(prefix) for prefix in ("choose.taken", "choose.missed", "choose.end"))
        self.function.emit(f"br i1 {cond}, label %{yes}, label %{no}")
        self.function.open(yes)
        taken()
        self.function.emit(f"br label %{end}")
        self.function.open(no)
        missed()
        self.function.emit(f"br label %{end}")
        self.function.open(end)

    def _reduce(self, reduce: Reduce, idx: tuple[str, ...]) -> Element:
        """One element of a reduction. The fold runs in the reduction's `acc`, and its result is rounded to the node's
        dtype. A float reduction of float16, bfloat16 or float32 is the lane tree, the order NATIVE allows: each lane
        folds its own elements and the lanes combine. Any other reduction folds the valid elements of its row in index
        order. A row with none sums to zero. The element is valid where its row has a valid lane, and a count is valid
        on each logical row, which may have none (see `boxes.py`)."""
        skip = 1 if reduce.keepdims else 0
        extent = (reduce.operand.shape[reduce.axis],)
        if reduce.op is Reduction.COUNT:
            count = self._lane_count(extent, self._tree_reader(reduce, idx), reduce.span)
            return Element(count, self._all(self.boxes.logical_conditions(reduce, idx)))
        if reduce.acc in TREE_DTYPES:
            return self._reduce_tree(reduce, extent, self._tree_reader(reduce, idx))

        def cell(k: tuple[str, ...]) -> Element:
            return self._read(reduce.operand, (*idx[: reduce.axis], *k, *idx[reduce.axis + skip :]), own=False)

        total, seen, _ = self._fold(reduce.op, reduce.acc, extent, cell, span=reduce.span)
        return Element(self.scalars.convert(reduce.acc, reduce.dtype, total, reduce.span), seen)

    def _tree_reader(self, reduce: Reduce, idx: tuple[str, ...]) -> Callable[[int, tuple[str, ...]], Element]:
        """The reader of the operand of `reduce` at output `idx`, for its lane tree: the element at the reduced
        coordinates `k`, held in the lane's register `register`. When `reads_in_place` holds, the row of `idx` starts at
        register `row * ceil(cols / lanes)`, and the tree's register is the offset within it, so a distributed operand
        is read at that register. Any other operand is read at the element's coordinates."""
        operand, skip = reduce.operand, 1 if reduce.keepdims else 0

        def at(k: tuple[str, ...]) -> tuple[str, ...]:
            return (*idx[: reduce.axis], *k, *idx[reduce.axis + skip :])

        in_place = reads_in_place(reduce, self.lanes, self._sequential()) and _reads_distributed(
            operand, self.distributed
        )
        if not in_place:
            return lambda _register, k: self._read(operand, at(k), own=False)
        row = self._linear(operand.shape[:-1], idx[: reduce.axis])
        base = self.function.compute(f"mul i64 {row}, {-(-operand.shape[-1] // self.lanes)}")

        def in_register(register: int, k: tuple[str, ...]) -> Element:
            saved, self._register = self._register, self.function.compute(f"add i64 {base}, {register}")
            element = self.element(operand, at(k))
            self._register = saved
            return element

        return in_register

    def _reduce_tree(
        self, reduce: Reduce, extent: tuple[int, ...], cell: Callable[[int, tuple[str, ...]], Element]
    ) -> Element:
        """A float reduction over the lane tree in float32: the operand widens, the total is computed over the lanes,
        and the result narrows back to the reduction's dtype. A sum or product with no valid lane is +0.0. The result is
        valid where a lane under it is."""
        span = reduce.span

        def lifted(register: int, k: tuple[str, ...]) -> Element:
            element = cell(register, k)
            return Element(self.scalars.convert(reduce.acc, F32, element.value, span), element.valid)

        total = self._lane_fold(reduce.op, extent, lifted)
        seen = self.function.compute(f"icmp ne i32 {self._lane_count(extent, lifted, span)}, 0")
        if reduce.op in (Reduction.SUM, Reduction.PROD):
            total = self.scalars.select(F32, seen, total, Literal.of(0.0, F32, span), span)
        return Element(self.scalars.convert(F32, reduce.dtype, total, span), seen)

    def _lane_fold(
        self,
        op: Reduction,
        shape: tuple[int, ...],
        cell: Callable[[int, tuple[str, ...]], Element],
        mapped: Callable[[Element], Element] = _as_is,
    ) -> str:
        """The float32 lane tree over the elements of `shape` that `cell` reads at an index tuple, from the lane's
        register that holds each, each passed through `mapped`. Lane t holds the elements t, t + lanes, ... in row-major
        order, so each lane reads only its own elements, and the total is the same in every lane."""
        if self._sequential():
            return self._fold(op, F32, shape, lambda k: mapped(cell(0, k)))[0]
        tree = LaneTree(self.lanes, self.function.dialect.target.reduction_warp)
        return self._tree_fold(tree, op, shape, cell, mapped, self._partials(PARTIAL))

    def _sequential(self) -> bool:
        """Whether this block's reductions fold their elements one after another on the thread, not over the lane tree.
        The host runs a block's threads one after another and splits their phases at barriers, so the tree's barriers
        would only cut the values a fold carries across them; the sum is the same up to the order NATIVE allows."""
        return self.function.dialect.shared_arguments

    def _partials(self, symbol: str) -> str:
        """The name a lane tree reads its partials array by. On the host the array is an argument of the thread, which
        the shared-array map names; the GPU dialects read the global itself, so their text is unchanged."""
        return self.arrays.operand(symbol) if self.function.dialect.shared_arguments else symbol

    def _lane_count(
        self, shape: tuple[int, ...], cell: Callable[[int, tuple[str, ...]], Element], span: Span | None
    ) -> str:
        """The number of valid elements of `shape`, as an int32 summed by the integer lane tree over the valid flags.
        Integer addition is exact in any order, so the count is exact before its float32 rounding."""
        if _count(shape) > INT32_MAX:
            raise TargetError(
                f"a reduction over {_count(shape)} elements", TARGET, COUNT_OPEN, COUNT_INSTEAD, span=span
            )
        if self._sequential():
            return self._fold(Reduction.SUM, I32, shape, lambda k: self._flag(cell(0, k)), span=span)[0]
        return self._tree_fold(
            LaneTree(self.lanes, self.function.dialect.target.reduction_warp, integer=True),
            Reduction.SUM,
            shape,
            cell,
            self._flag,
            self._partials(PARTIAL_COUNT),
        )

    def _flag(self, element: Element) -> Element:
        """The element's validity as an int32, 1 when valid and 0 when not, always valid itself."""
        return Element(self.function.compute(f"zext i1 {element.valid} to i32"), TRUE)

    def _tree_fold(
        self,
        tree: LaneTree,
        op: Reduction,
        shape: tuple[int, ...],
        cell: Callable[[int, tuple[str, ...]], Element],
        mapped: Callable[[Element], Element],
        partial: str,
    ) -> str:
        """Runs `tree` over the elements of `shape`, each read by `cell` from its register and passed through `mapped`.
        The tree's barriers make this a block-wide step, so every lane runs it."""
        lane = self._lane()

        def register(index: int, position: str, inside: str) -> tuple[str, str]:
            if inside != TRUE:  # an element past the end reads the first one, and the tree folds it as invalid
                position = self.function.compute(f"select i1 {inside}, i64 {position}, i64 0")
            element = mapped(cell(index, self._unravel(position, shape)))
            return element.value, self._all((element.valid, inside))

        return tree.reduce(self.function, op, lane, register, _count(shape), partial)

    def _lane(self) -> str:
        """The block's thread rank as an i64 operand."""
        return self.function.compute(f"zext i32 {self.scalars.coordinates.value('block.thread_rank', None)} to i64")

    def _unravel(self, linear: str, shape: tuple[int, ...]) -> tuple[str, ...]:
        """The index tuple of the row-major position `linear` (an i64 operand) in `shape`."""
        coordinates: list[str] = []
        for extent in reversed(shape[1:]):
            coordinates.append(self.function.compute(f"urem i64 {linear}, {extent}"))
            linear = self.function.compute(f"udiv i64 {linear}, {extent}")
        coordinates.append(linear)
        return tuple(reversed(coordinates))

    def _blocked(self, expr: Blocked, idx: tuple[str, ...]) -> Element:
        """A block template at result element `idx`. A reduction folds the lanes of the block that starts at `idx` times
        its step, and a shape-keeping template normalizes the element by the block that holds it."""
        if (refusal := unlowered(expr.template, expr.operand.dtype)) is not None:
            reason, instead = refusal
            raise TargetError(f"`{expr.template}` of {expr.operand.dtype}", TARGET, reason, instead, span=expr.span)
        if expr.body is not None:
            return self._block_map(expr, expr.body, idx)
        if BLOCK_TEMPLATES[expr.template].kind is BlockKind.KEEP:
            return self._block_keep(expr, idx)
        origin = tuple(
            self.function.compute(f"mul i64 {index}, {step}") for index, step in zip(idx, expr.step, strict=True)
        )
        return self._block_reduction(expr, origin)

    def _block_reduction(self, expr: Blocked, origin: tuple[str, ...]) -> Element:
        """A reduction template over the block at `origin`. A float block, as every arithmetic template is, folds over
        the lane tree in float32, the order NATIVE allows. Any other folds its valid lanes in row-major order. A block
        with no valid lane is invalid."""
        span = expr.span
        arithmetic = BLOCK_TEMPLATES[expr.template].arithmetic
        dtype = F32 if arithmetic or expr.operand.dtype in TREE_DTYPES else expr.operand.dtype

        def cell(p: tuple[str, ...]) -> Element:
            return self._block_lane(expr, origin, p, dtype)

        def fold(op: Reduction, lane: Callable[[str], str] = _same) -> tuple[str, str, str]:
            if dtype == F32:
                return self._tree_block(expr.block, op, lambda _register, p: cell(p), lane, span)
            total, seen, number = self._fold(op, dtype, expr.block, cell, lane, span)
            return total, seen, self.scalars.convert(sint(64), dtype, number, span)

        match expr.template:
            case "max" | "min" | "sum" | "prod":
                total, seen, _ = fold(Reduction(expr.template))
            case "mean":
                summed, seen, count = fold(Reduction.SUM)
                total = self.scalars.binary(Op.DIV, dtype, summed, count, span)
            case "norm":
                squares, seen, _ = fold(Reduction.SUM, lambda v: self.scalars.binary(Op.MUL, dtype, v, v, span))
                total = self.scalars.math(Fn.SQRT, dtype, (squares,), span)
            case _:  # logsumexp: the largest valid lane, then the sum of the exponentials below it
                top, seen, _ = fold(Reduction.MAX)

                def below(v: str) -> str:
                    shifted = self.scalars.binary(Op.SUB, dtype, v, top, span)
                    return self.scalars.math(Fn.EXP, dtype, (shifted,), span)

                summed = fold(Reduction.SUM, below)[0]
                total = self.scalars.binary(Op.ADD, dtype, top, self.scalars.math(Fn.LOG, dtype, (summed,), span), span)
        return Element(self.scalars.convert(dtype, expr.dtype, total, span), seen)

    def _block_map(self, expr: Blocked, body: BlockBody, idx: tuple[str, ...]) -> Element:
        """A block map at element `idx`: the body is printed over the block that holds `idx`, its placeholder reading
        the block's lanes, and the element is the body's element at the offset of `idx` in that block."""
        origin = tuple(self._block_origin(index, size) for index, size in zip(idx, expr.block, strict=True))
        offset = tuple(
            self.function.compute(f"sub i64 {index}, {start}") for index, start in zip(idx, origin, strict=True)
        )

        def lane(p: tuple[str, ...]) -> Element:
            return self._block_lane(expr, origin, p, expr.operand.dtype)

        outer, self._blocks = self._blocks, {**self._blocks, body.placeholder: lane}
        result = self.element(body.expr, offset)
        self._blocks = outer
        return result

    def _block_reduce(self, reduce: Reduce, idx: tuple[str, ...]) -> Element:
        """A reduction inside a block map's body: its operand's lanes along the axis fold one at a time in index order
        from the first, which is the order the body is pinned to. Only valid lanes count, and the result is valid when
        one lane is."""
        span, axis, acc = reduce.span, reduce.axis, reduce.acc
        before, after = idx[:axis], idx[axis + 1 :] if reduce.keepdims else idx[axis:]

        def cell(p: tuple[str, ...]) -> Element:
            lane = self._read(reduce.operand, (*before, *p, *after), own=False)
            return Element(self.scalars.convert(reduce.operand.dtype, acc, lane.value, span), lane.valid)

        op = Reduction.SUM if reduce.op is Reduction.COUNT else reduce.op
        total, seen, number = self._fold(op, acc, (reduce.operand.shape[axis],), cell, span=span)
        if reduce.op is Reduction.COUNT:
            return Element(self.scalars.convert(sint(64), reduce.dtype, number, span), TRUE)
        return Element(self.scalars.convert(acc, reduce.dtype, total, span), seen)

    def _tree_block(
        self,
        block: tuple[int, ...],
        op: Reduction,
        cell: Callable[[int, tuple[str, ...]], Element],
        lane: Callable[[str], str],
        span: Span | None,
    ) -> tuple[str, str, str]:
        """A block folded over the lane tree in float32: its total with `lane` applied to each valid value, whether any
        lane is valid, and the count of valid lanes as a float32."""
        total = self._lane_fold(op, block, cell, mapped=lambda element: Element(lane(element.value), element.valid))
        number = self._lane_count(block, cell, span)
        seen = self.function.compute(f"icmp ne i32 {number}, 0")
        return total, seen, self.scalars.convert(sint(32), F32, number, span)

    def _conv(self, expr: Conv, idx: tuple[str, ...]) -> Element:
        """The window of the operand at `idx`, summed against the weight in float32: one fused multiply-add per weight
        element, from zero, in row-major window order. The window is valid when every lane is, and the weight's invalid
        lanes already read as zero."""
        if (refusal := unlowered("conv", expr.operand.dtype)) is not None:
            reason, instead = refusal
            raise TargetError(f"`conv` of {expr.operand.dtype}", TARGET, reason, instead, span=expr.span)
        span, total, valid = expr.span, self.function.generated("conv"), self.function.generated("conv.valid")
        self.function.local(total, str(ScalarType.of(F32, span)))
        self.function.store(total, Literal.of(0, F32, span))
        self.function.local(valid, VALID)
        self.function.store(valid, "true")

        def window(p: tuple[str, ...]) -> None:
            cells = tuple(
                self.function.compute(f"add i64 {index}, {offset}") for index, offset in zip(idx, p, strict=True)
            )
            lane = self._read(expr.operand, cells, own=False)
            weight = self._read(expr.weight, p, own=False)
            operand = self.scalars.convert(expr.operand.dtype, F32, lane.value, span)
            tap = self.scalars.convert(expr.weight.dtype, F32, weight.value, span)
            self.function.store(total, self.scalars.math(Fn.FMA, F32, (operand, tap, self.function.load(total)), span))
            self.function.store(valid, self._all((self.function.load(valid), lane.valid)))

        self.loops(expr.weight.shape, window)
        result = self.scalars.convert(F32, expr.dtype, self.function.load(total), span)
        return Element(result, self.function.load(valid))

    def _block_keep(self, expr: Blocked, idx: tuple[str, ...]) -> Element:
        """A shape-keeping template at element `idx`: the largest valid lane
        of the block is subtracted before the exponentials, and the exponentials of its valid lanes sum to the
        normalizer. It folds in the operand's type, which capture chooses: a float32 block on the lane tree, and any
        other, a float64 block, on the sequential fold."""
        span, dtype = expr.span, expr.operand.dtype
        origin = tuple(self._block_origin(index, size) for index, size in zip(idx, expr.block, strict=True))

        def cell(p: tuple[str, ...]) -> Element:
            return self._block_lane(expr, origin, p, dtype)

        def shifted(value: str, top: str) -> str:
            return self.scalars.binary(Op.SUB, dtype, value, top, span)

        def exponential(value: str, top: str) -> str:
            return self.scalars.math(Fn.EXP, dtype, (shifted(value, top),), span)

        if dtype == F32:
            top = self._lane_fold(Reduction.MAX, expr.block, lambda _register, p: cell(p))

            def below(lane: Element) -> Element:
                return Element(exponential(lane.value, top), lane.valid)

            total = self._lane_fold(Reduction.SUM, expr.block, lambda _register, p: cell(p), mapped=below)
        else:
            top = self._fold(Reduction.MAX, dtype, expr.block, cell, span=span)[0]
            total = self._fold(
                Reduction.SUM, dtype, expr.block, cell, lambda value: exponential(value, top), span=span
            )[0]
        element = self.element(expr.operand, idx)
        difference = shifted(element.value, top)
        if expr.template == "softmax":
            weight = self.scalars.math(Fn.EXP, dtype, (difference,), span)
            result = self.scalars.binary(Op.DIV, dtype, weight, total, span)
        else:
            logarithm = self.scalars.math(Fn.LOG, dtype, (total,), span)
            result = self.scalars.binary(Op.SUB, dtype, difference, logarithm, span)
        return Element(result, element.valid)

    def _block_lane(self, expr: Blocked, origin: tuple[str, ...], offset: tuple[str, ...], dtype: Dtype) -> Element:
        """The operand's element at the lane `origin + offset * dilation` of a block, converted to `dtype`."""
        cells = []
        for start, index, dilation in zip(origin, offset, expr.dilation, strict=True):
            scaled = self.function.compute(f"mul i64 {index}, {dilation}")
            cells.append(self.function.compute(f"add i64 {start}, {scaled}"))
        element = self._read(expr.operand, tuple(cells), own=False)
        return Element(self.scalars.convert(expr.operand.dtype, dtype, element.value, expr.span), element.valid)

    def _block_origin(self, index: str, size: int) -> str:
        """The first element of the block of `size` that holds element `index`."""
        block = self.function.compute(f"udiv i64 {index}, {size}")
        return self.function.compute(f"mul i64 {block}, {size}")

    def _fold(
        self,
        op: Reduction,
        dtype: Dtype,
        shape: tuple[int, ...],
        cell: Callable[[tuple[str, ...]], Element],
        lane: Callable[[str], str] = _same,
        span: Span | None = None,
    ) -> tuple[str, str, str]:
        """Folds the valid elements that `cell` gives over `shape` in row-major order, each first mapped by `lane`. The
        first valid element starts the fold. Returns the fold, whether any element was valid, and how many were."""
        name = self.function.label("fold")
        acc, seen, number = f"{name}.acc", f"{name}.seen", f"{name}.count"
        self.function.local(acc, str(ScalarType.of(dtype, span)))
        self.function.local(seen, VALID)
        self.function.local(number, "i64")
        self.function.store(acc, Literal.of(0, dtype, span))
        self.function.store(seen, "false")
        self.function.store(number, "0")

        def take(idx: tuple[str, ...]) -> None:
            element = cell(idx)
            value = lane(element.value)
            taken, skipped = self.function.label("fold.taken"), self.function.label("fold.skip")
            self.function.emit(f"br i1 {element.valid}, label %{taken}, label %{skipped}")
            self.function.open(taken)
            previous = self.function.load(acc)
            combined = self._combine(op, dtype, previous, value, span)
            first = self.function.load(seen)
            self.function.store(acc, self.scalars.select(dtype, first, combined, value, span))
            self.function.store(seen, "true")
            self.function.store(number, self.function.compute(f"add i64 {self.function.load(number)}, 1"))
            self.function.emit(f"br label %{skipped}")
            self.function.open(skipped)

        self.loops(shape, take)
        return self.function.load(acc), self.function.load(seen), self.function.load(number)

    def _combine(self, op: Reduction, dtype: Dtype, previous: str, value: str, span: Span | None) -> str:
        """The fold of two elements in the reduction's order: a sum, a product, or a maximum or minimum that keeps a NaN
        it already holds."""
        match op:
            case Reduction.PROD:
                return self.scalars.binary(Op.MUL, dtype, previous, value, span)
            case Reduction.MAX | Reduction.MIN:
                ordered = Op.GT if op is Reduction.MAX else Op.LT
                beats = self.scalars.binary(ordered, dtype, previous, value, span)
                unordered = self.scalars.binary(Op.NE, dtype, previous, previous, span)
                keep = self.function.compute(f"or i1 {beats}, {unordered}")
                return self.scalars.select(dtype, keep, previous, value, span)
            case _:
                return self.scalars.binary(Op.ADD, dtype, previous, value, span)

    def _cells(
        self, tensor: TensorRef, slices: tuple[SliceExpr, ...], idx: tuple[str, ...]
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """The cells of a tile element in its tensor, and the i1 conditions that it lies inside. A squeezed axis is at
        its start; every other axis is its start plus the element's index, and a bounded slice also ends before its
        stop."""
        cells: list[str] = []
        conditions: list[str] = []
        for axis, (sl, index) in enumerate(tile_axes(slices, idx)):
            start = self.scalars.memory.index(sl.start)
            cell = start if sl.squeeze else self.function.compute(f"add i64 {start}, {index}")
            cells.append(cell)
            conditions.append(self.function.compute(f"icmp ult i64 {cell}, {tensor_extent(tensor, axis)}"))
            if sl.stop is not None:
                bound = self.function.compute(f"sub i64 {self.scalars.memory.index(sl.stop)}, {start}")
                conditions.append(self.function.compute(f"icmp slt i64 {index}, {bound}"))
        return tuple(cells), tuple(conditions)

    def _read(self, operand: Expr, idx: tuple[str, ...], own: bool) -> Element:
        """The element of `operand` at `idx`. A read at the reader's own coordinates is computed in place, and so is a
        read of an operand that was not staged. Any other read of a staged operand loads the element from the shared
        arrays that its owning lanes filled before the statement's loops."""
        stage = None if own else self._stages.get(stage_key(operand))
        if stage is None:
            return self.element(operand, idx)
        return self._staged_read(stage, idx)

    def _prepare_statement(self, expr: Expr, in_frame: bool) -> None:
        """Emits, before the loops of a statement whose value is `expr`, the stages of the operands that it reads
        through a stage. A stage lives in one statement, since its variable may be assigned again before the next. So
        does each relayout, fragment and reshape flag, which the statement's own registers hold. `in_frame` says the
        loops run over a register frame, so an elementwise node reads its operands in place."""
        self._refuse_unlowered(expr)
        self._stages, self._moved, self._flags = {}, {}, {}
        if isinstance(expr, Relayout | FromFragment) and not in_frame:
            self._stage_held(expr)
        self._prepare(expr, in_frame)

    def _refuse_unlowered(self, expr: Expr) -> None:
        """Refuses by name the tile steps that capture builds and this printer does not lower yet, which the IL path
        plans: the running product `cumprod()` and the reversal `flip()`."""
        for node in nested(expr):
            match node:
                case Scan(op=ScanOp.MUL):
                    name, instead = "`cumprod()`", "multiply along the axis in a loop over the tile, or scan on host"
                case Reverse():
                    name, instead = "`flip()`", "reverse the axis on the host, before the launch"
                case _:
                    continue
            raise TargetError(name, self.target.arch, f"{name} has no lowering here yet", instead, span=node.span)

    def _prepare(self, expr: Expr, in_frame: bool) -> None:
        """Prepares each operand that `expr` reads, so that the stages of a statement are emitted before its loops. A
        shared fill is a stage of its own, so every read of it, its own lane's included, takes it from shared memory. A
        relayout or fragment is staged when its reader takes it at other coordinates than its lane's registers: any
        reader that is not an elementwise node in a register frame, and an elementwise node that broadcasts it."""
        if isinstance(tile := expr.type, TileType) and isinstance(expr, Fill) and expr.space is Space.SHARED:
            self._stage(expr, tile)
            return
        for operand, access in _reads(expr):
            in_place = (
                in_frame and access is Access.IN_PLACE and (isinstance(expr, ELEMENTWISE) or is_elementwise(expr))
            )
            if isinstance(operand, Relayout | FromFragment) and not in_place:
                self._stage_held(operand)
            else:
                self._prepare_read(operand, access, in_frame, expr)

    def _prepare_read(self, operand: Expr, access: Access, in_frame: bool, reader: Expr | None = None) -> None:
        """Stages an operand that its reader takes from other coordinates and that holds distributed state: a keepdims
        broadcast of a distributed variable, or a gathered operand that reads one. The stage follows the stages of its
        own operands, so every reader takes the element from the stage at its own coordinates. Any other operand is read
        in place or at its coordinates, and an operand that holds no lane state, or that is empty, needs no stage."""
        tile = operand.type
        if not isinstance(tile, TileType) or 0 in tile.shape or _replicable(operand):
            return
        self._prepare(operand, in_frame and access is Access.IN_PLACE)
        broadcast = access is Access.BROADCAST and isinstance(operand, Var) and operand.name in self.distributed
        if broadcast or (access is Access.GATHER and _reads_distributed(operand, self.distributed)):
            self._tabulate(operand)
            self._stage(operand, tile, transposed=reader if isinstance(reader, Transpose) else None)

    def _prepare_product(self, operand: Expr) -> TileType | None:
        """Prepares an operand of a product for its stage, and gives the tile it stages, or None.
        A product stages each operand whole, even one that holds no lane state, since each element of the product reads
        its row or column from the stage. An empty operand has no element to read, and a copy ring's operand is read
        from its ring slot, so neither takes a stage."""
        tile = operand.type
        if not isinstance(tile, TileType) or 0 in tile.shape or isinstance(operand, RingRead):
            return None
        self._prepare(operand, False)
        self._tabulate(operand)
        return tile

    def _stage(self, expr: Expr, tile: TileType, transposed: Transpose | None = None) -> None:
        """Stores every element of `expr` into block-shared memory, for the reads of the statement.
        Two barriers bracket the stores: the first frees the arrays for reuse by an earlier run of the statement, the
        second orders the stores before any read. A stage the statement already holds is kept."""
        if stage_key(expr) in self._stages:
            return
        self.function.barrier()
        self._fill_stage(expr, self._declare_stage(expr, tile, masked=False, transposed=transposed), masked=False)
        self.function.barrier()

    def _declare_stage(self, expr: Expr, tile: TileType, *, masked: bool, transposed: Transpose | None = None) -> Stage:
        """The stage of `expr` in block-shared memory, declared and counted against the kernel's budget.
        A `masked` stage holds zero at each invalid element, which is all a product reads of it, and a fill is valid
        everywhere, so neither keeps a validity array. A transposed reader takes the padded layout its lanes read with
        no conflict, where one exists."""
        span, dtype = expr.span, tile.dtype
        layout, size = plane(tile.shape, dtype.storage_bytes)
        if transposed is not None and isinstance(reader := transposed.type, TileType):
            padded = transposed_layout(tile.shape, dtype.storage_bytes, self.lanes, tile.layout, reader.layout)
            if padded is not None:
                layout, size = padded, tile.shape[0] * padded.swizzle.row_stride
        plain = masked or isinstance(expr, Fill)
        declare = self._reserve((1 if plain else 2) * size, f"staging a tile of {tile.shape} {dtype}", span)
        symbol = f"@{self.function.generated('stage')}"
        declare(symbol, "i8", size, SHARED_ALIGNMENT, 1)
        if not plain:
            declare(f"{symbol}.valid", "i8", size, 1, 1)
        return Stage(
            values=symbol,
            valids=None if plain else f"{symbol}.valid",
            layout=layout,
            shape=tile.shape,
            element=str(ScalarType.of(dtype, span)),
            align=_alignment(dtype),
        )

    def _fill_stage(self, expr: Expr, stage: Stage, *, masked: bool) -> None:
        """Stores every element of `expr` in its declared `stage`, between the caller's two barriers.
        Each lane stores its own registers, and only the ones inside the tile. An untabled expression is computed in
        the replicated loops instead, so every lane reaches its collective at the same element, and the lane that owns
        an element stores it. A `masked` stage stores zero for each invalid element, and moves several elements per
        instruction where its tile is whole and contiguous (`_stage_wide`)."""
        tile = expr.type
        assert isinstance(tile, TileType), "a staged expression is a tile"
        frame = None if untabled(expr) else lane_map(tile.layout, tile.shape, self.lanes)

        def store(idx: tuple[str, ...], _slot: str, inside: str) -> None:
            owned = inside if frame is not None else self._owned(tile, idx)
            self._store_stage(expr, stage, idx, owned, masked)

        def each_element() -> None:
            self._elements(tile.shape, frame, store)

        width = self._wide_width(expr, tile, stage.layout) if masked else 1
        if width > 1:
            assert isinstance(expr, TileLoad), "a wide stage reads a tile load"
            self._choose(self._contiguous(expr, tile), lambda: self._stage_wide(expr, stage, width), each_element)
        else:
            each_element()
        self._stages[stage_key(expr)] = stage

    def _wide_width(self, expr: Expr, tile: TileType, layout: SharedLayout) -> int:
        """The elements of a row that one instruction of the stage of `expr` moves, 1 for one at a time.
        It is the widest power of two the target moves that divides the row. Only a float16 or float32 tile read from a
        launch tensor into a padded stage moves wide, and only in a kernel with no failure state, where a failed lane
        must read nothing."""
        wide = (
            isinstance(expr, TileLoad)
            and not isinstance(expr, RingRead)
            and expr.tensor.space is Space.GLOBAL
            and tile.dtype in (F16, F32)
            and Memory.element(expr.tensor, expr.span) == tile.dtype
            and not layout.swizzle.bits
            and self.failure is None
        )
        width = self.function.dialect.wide_tile_load if wide else 1
        while width > 1 and tile.shape[-1] % width:
            width //= 2
        return width

    def _contiguous(self, expr: TileLoad, tile: TileType) -> str:
        """The i1 that each row of the tile `expr` reads is one run of memory with no invalid lane.
        The tile lies whole inside its tensor, whose elements along the tile's last axis are one stride apart."""
        axis = max(axis for axis, sl in enumerate(expr.slices) if not sl.squeeze)
        unit = self.function.compute(f"icmp eq i64 {Memory.stride(expr.tensor, axis)}, 1")
        return self._all((self.boxes.whole(self.boxes.box(expr), tile.shape), unit))

    def _stage_wide(self, expr: TileLoad, stage: Stage, width: int) -> None:
        """Stores the tile `expr` in its stage `width` elements at a time.
        The lanes deal the runs of each row among themselves, and a lane moves each of its runs with one vector load
        and one vector store."""
        f, span = self.function, expr.span
        vector = f"<{width} x {stage.element}>"
        runs = (*stage.shape[:-1], stage.shape[-1] // width)
        shared = SharedAddress(f, stage.values, stage.layout, self.arrays)

        def move(idx: Sequence[str], _slot: str, inside: str) -> None:
            first = (*idx[:-1], f.compute(f"mul i64 {idx[-1]}, {width}"))
            cells, _ = self._cells(expr.tensor, expr.slices, first)
            source = self._vector_pointer(self.scalars.memory.address(expr.tensor, cells, span), stage.element, vector)
            target = self._shared(vector, shared.pointer(*self._cell(stage.shape, first)))

            def copy() -> None:
                loaded = f.compute(f"load {vector}, {source}, align {stage.align}")
                f.emit(f"store {vector} {loaded}, {target}, align {stage.align}")

            self._guarded(inside, copy)

        tile = expr.type
        assert isinstance(tile, TileType), "a tile load has a tile type"
        self._elements(runs, lane_map(tile.layout, runs, self.lanes), move)

    def _vector_pointer(self, pointer: str, element: str, vector: str) -> str:
        """The typed pointer operand `pointer` to an element, as a pointer to the `vector` that starts there.
        A typed pointer is recast, and an opaque one already serves."""
        if not self.function.dialect.typed:
            return pointer
        kind = vector + pointer.rsplit(" ", 1)[0].removeprefix(element)
        return f"{kind} {self.function.compute(f'bitcast {pointer} to {kind}')}"

    def _reserve(self, need: int, what: str, span: Span | None) -> Callable[[str, str, int, int, int], None]:
        """Spends `need` bytes of the kernel's block-shared budget on `what`, and returns the callable that declares its
        globals. A tile past the budget is refused with the bytes left, and a kernel without a module has nowhere to
        declare its arrays."""
        if self._spent + need > self.shared_budget:
            raise TargetError(
                what,
                TARGET,
                f"its staging needs {need} bytes of block-shared memory, and {self.shared_budget - self._spent} of the "
                f"kernel's {self.shared_budget} bytes are left",
                "use smaller tiles",
                span=span,
            )
        self._spent += need
        return self.arrays.declare

    def _store_stage(self, expr: Expr, stage: Stage, idx: tuple[str, ...], owned: str, masked: bool) -> None:
        """Stores the element at `idx` of `expr` in the stage, when `owned` says this lane holds it. The element is
        computed before the guard, since it may hold a collective that every lane must reach."""
        f = self.function
        element = self.element(expr, idx)
        value = self._masked(element, expr.dtype, expr.span) if masked else element.value
        row, col = self._cell(stage.shape, idx)
        stored, skipped = f.label("stage.store"), f.label("stage.skip")
        f.emit(f"br i1 {owned}, label %{stored}, label %{skipped}")
        f.open(stored)
        value_pointer = self._shared(
            stage.element, SharedAddress(f, stage.values, stage.layout, self.arrays).pointer(row, col)
        )
        f.emit(f"store {stage.element} {value}, {value_pointer}, align {stage.align}")
        if stage.valids is not None:
            valid_pointer = self._shared(
                VALID, SharedAddress(f, stage.valids, stage.layout, self.arrays).pointer(row, col)
            )
            f.emit(f"store {VALID} {element.valid}, {valid_pointer}, align 1")
        f.emit(f"br label %{skipped}")
        f.open(skipped)

    def _staged_read(self, stage: Stage, idx: tuple[str, ...]) -> Element:
        """The element at `idx` of a staged tile: its value and its validity, loaded from the shared arrays. A stage
        without a validity array is valid at every element."""
        f = self.function
        row, col = self._cell(stage.shape, idx)
        value_pointer = self._shared(
            stage.element, SharedAddress(f, stage.values, stage.layout, self.arrays).pointer(row, col)
        )
        loaded = f.compute(f"load {stage.element}, {value_pointer}, align {stage.align}")
        if stage.valids is None:
            return Element(loaded, TRUE)
        valid_pointer = self._shared(VALID, SharedAddress(f, stage.valids, stage.layout, self.arrays).pointer(row, col))
        return Element(loaded, f.compute(f"load {VALID}, {valid_pointer}, align 1"))

    def _shared(self, element: str, pointer: str) -> str:
        """The block-shared `pointer` as a pointer to `element`s, the operand of its load or store."""
        return self.function.dialect.typed_pointer(self.function, SHARED_SPACE, element, pointer)

    def _cell(self, shape: tuple[int, ...], idx: tuple[str, ...]) -> tuple[str, str]:
        """The row and column of the element at `idx` in the shared plane of its tile: the last axis is the columns, and
        the other axes flatten into rows."""
        if not idx:
            return "0", "0"
        return self._linear(shape[:-1], idx[:-1]), idx[-1]

    def _read_local(self, name: str, tile: TileType, idx: tuple[str, ...]) -> Element:
        slot = self._slot(name, tile, idx)
        element = ScalarType.of(tile.dtype)
        value_pointer = self.function.element(name, element, slot)
        valid_pointer = self.function.element(f"{name}.valid", VALID, slot)
        loaded = self.function.compute(f"load {element}, {value_pointer}, align {_alignment(tile.dtype)}")
        return Element(loaded, self.function.compute(f"load {VALID}, {valid_pointer}, align 1"))

    def _slot(self, name: str, tile: TileType, idx: tuple[str, ...]) -> str:
        """The slot of the element at `idx` in local `name`: the register of the frame being printed when the local is a
        distributed variable, which a read keeps to its own elements, else the row-major position."""
        if name not in self.distributed:
            return self._linear(tile.shape, idx)
        if self._register is None:
            raise RuntimeError(f"the distributed tile {name} is read outside the register frame that holds it")
        return self._register

    def _store_local(self, name: str, element: str, align: int, linear: str, operand: str) -> None:
        pointer = self.function.element(name, element, linear)
        self.function.emit(f"store {element} {operand}, {pointer}, align {align}")

    def _linear(self, shape: tuple[int, ...], idx: tuple[str, ...]) -> str:
        """The row-major position of an element in its tile."""
        total = idx[0] if idx else "0"
        for extent, index in zip(shape[1:], idx[1:], strict=True):
            total = self.function.compute(f"mul i64 {total}, {extent}")
            total = self.function.compute(f"add i64 {total}, {index}")
        return total

    def _all(self, conditions: Iterable[str]) -> str:
        """The `and` of the distinct i1 conditions that are not known to hold, or `true` when none is left. One operand
        read twice in an expression reports the same mask twice, and `a and a` is `a`."""
        operands = list(dict.fromkeys(condition for condition in conditions if condition != TRUE))
        if not operands:
            return TRUE
        total = operands[0]
        for operand in operands[1:]:
            total = self.function.compute(f"and i1 {total}, {operand}")
        return total


def _reads(expr: Expr) -> tuple[tuple[Expr, Access], ...]:
    """The operands of `expr`, each with how `expr` reads it. A keepdims operand is broadcast over its size-1 axes. A
    transposed, padded or convolved operand is gathered at other coordinates. A reduced or blocked operand is folded
    in place by its own lanes, so it is neither broadcast nor gathered."""
    match expr:
        case Conv(operand=operand, weight=weight):
            return ((operand, Access.GATHER), (weight, Access.GATHER))
        case Transpose(operand=operand) | Pad(operand=operand) | Repeat(operand=operand) | Unfold(operand=operand):
            return ((operand, Access.GATHER),)
        case Reshape(operand=operand):
            return ((operand, Access.GATHER),)
        case Reduce(operand=operand) | Blocked(operand=operand):
            return ((operand, Access.IN_PLACE),)
    return tuple(
        (operand, Access.BROADCAST if keepdims_broadcast(operand.shape, expr.shape) else Access.IN_PLACE)
        for operand in children(expr)
    )


def _elementwise_loads(expr: Expr) -> tuple[TileLoad, ...] | None:
    """The tile loads each element of the tile `expr` is computed from, or None where it is not elementwise.

    Each tile node must be an elementwise operation, a table read, a constant fill, a name a `Local` of it binds, or a
    load of a launch tensor in the shape of `expr`."""
    tile = expr.type
    assert isinstance(tile, TileType), "a stored value is a tile"
    wanted = tile.shape
    loads: list[TileLoad] = []

    def visit(node: Expr, bound: frozenset[str]) -> bool:
        shape = node.type.shape if isinstance(node.type, TileType) else None
        if shape is None:
            return True
        if isinstance(node, Local):
            return visit(node.value, bound) and visit(node.body, bound | {node.name})
        if isinstance(node, TileLoad):
            loads.append(node)
            return not isinstance(node, RingRead) and shape == wanted and node.tensor.space is Space.GLOBAL
        lanewise = is_elementwise(node) or (isinstance(node, Intrinsic) and node.name.startswith(TABLE_PREFIX))
        return (
            (isinstance(node, Var) and node.name in bound)
            or (isinstance(node, Fill) and node.space is not Space.SHARED)
            or (lanewise and all(visit(child, bound) for child in children(node)))
        )

    return tuple(loads) if visit(expr, frozenset()) and loads else None


def _rereads(stmt: TileStore) -> bool:
    """Whether the value of `stmt` reads the tensor it stores to inside a block, a convolution or a reduction, which
    take elements that other lanes store. An in-place block map reads the block's elements for its mean, so every read
    must come before the first store."""
    return any(
        isinstance(node, Blocked | Conv | Reduce)
        and any(isinstance(found, TileLoad) and found.tensor == stmt.tensor for found in nested(node))
        for node in nested(stmt.value)
    )


def _tabled(expr: Expr) -> TypeGuard[Reduce | Blocked]:
    """Whether `expr` is a reduction whose outputs are tabled: a Reduce, or a Blocked template that reduces its own
    block, as opposed to one that keeps the shape."""
    return isinstance(expr, Reduce) or (
        isinstance(expr, Blocked) and BLOCK_TEMPLATES[expr.template].kind is BlockKind.REDUCE
    )


def _reads_distributed(expr: Expr, distributed: frozenset[str]) -> bool:
    """Whether `expr` reads a distributed tile variable, whose elements a lane holds only in its own registers."""
    if isinstance(expr, Var):
        return expr.name in distributed
    return any(_reads_distributed(child, distributed) for child in children(expr))


def _replicable(expr: Expr) -> bool:
    """Whether `expr` holds no lane state: it reads no tile variable, no collective and no shared fill, so any lane
    computes it at any coordinates from memory and constants."""
    match expr:
        case Var():
            return not isinstance(expr.type, TileType)
        case Fill(space=Space.SHARED) | Reduce() | Blocked() | FragmentRead() | FromFragment() | Relayout():
            return False
    return all(_replicable(child) for child in children(expr))


def _nonnegative(expr: Expr) -> bool:
    """Whether a slice start is never negative: a non-negative constant, a loop index, a block origin (an unsigned block
    index cast and multiplied or added with such terms), or a local bound to one of them. Any other start is not known
    to be."""
    match expr:
        case Const():
            return int(expr.value) >= 0
        case Var():
            return True
        case Cast(operand=operand):
            return operand.dtype.kind is Kind.UINT or _nonnegative(operand)
        case Local():
            return _nonnegative(inlined(expr))
        case Binary(op=Op.ADD | Op.MUL, lhs=lhs, rhs=rhs):
            return _nonnegative(lhs) and _nonnegative(rhs)
    return False


def _count(shape: tuple[int, ...]) -> int:
    total = 1
    for extent in shape:
        total *= extent
    return total


def _alignment(dtype: Dtype) -> int:
    return dtype.storage_bytes


def _chunk_bytes(shape: tuple[int, ...], elem_bytes: int) -> int | None:
    """The widest cp.async size that holds whole elements and divides a row of the tile, or None when no size does."""
    row = shape[-1] * elem_bytes
    return next((width for width in CHUNK_BYTES if width % elem_bytes == 0 and row % width == 0), None)
