import math
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import replace
from enum import StrEnum, auto

from krn._internals.dataclass import node, value
from krn.compiler.contract import ReductionOrder
from krn.compiler.dtypes import BF16, F16, F32, Dtype
from krn.compiler.ir import Fn
from krn.compiler.ir import Op as Arith
from krn.compiler.matrix import plane
from krn.facts.targets import Dtype as Token
from krn.facts.targets import MatrixUnit, Target

from ..builder import Builder, Rewriter
from ..context import Context, Pass, Refusal
from ..ops import (
    AllocShared,
    BarrierScope,
    Binary,
    Cast,
    Const,
    Dot,
    Fill,
    For,
    Index,
    IndexKind,
    MakeView,
    Op,
    TileLoad,
    TileStore,
    ViewDim,
    Yield,
)
from ..regions import Decision, Kernel, Region, defs, kernel_ops, uses, walk
from ..types import INDEX, FragRole, FragType, Level, PtrType, Space, TileType, ViewType, element
from ..values import Value

DIRECT_GLOBAL = False
REGISTERS = 64  # the accumulators one thread keeps across a k loop, at most


class RouteKind(StrEnum):
    """How a product runs: on the matrix unit, in scalar accumulators each thread keeps in registers, or as a fold
    of the accumulator tile. The first two are resident: their accumulators stay with their lanes across a loop."""

    MMA = auto()
    REGISTERS = auto()
    FMA = auto()

    @property
    def resident(self) -> bool:
        return self is not RouteKind.FMA

    @property
    def arithmetic(self) -> str:
        """The arithmetic a route runs, which `explain` names and a receipt keeps: the unit's, or fused
        multiply-adds in k order wherever their accumulators are held."""
        return "mma" if self is RouteKind.MMA else "fma"


class ProductShape(StrEnum):
    """How a product's shape stands against the matrix unit's block: the size axis of SPEC 11 for a product."""

    THIN = auto()
    RAGGED = auto()
    FEW = auto()
    WHOLE = auto()


@value
class MatrixFacts:
    """The target facts a product reads (the matrix unit, its dtypes, the group width, the threads, the shared bytes and
    the reduction order). Each is a `target` constant of the planned text where an operation reads it."""

    unit: MatrixUnit
    dtypes: frozenset[Dtype]
    group_width: int
    threads: int
    shared_bytes: int
    order: ReductionOrder

    @classmethod
    def of(cls, target: Target, *, threads: int, order: ReductionOrder) -> MatrixFacts:
        """The matrix facts of `target`: the dtypes are the floats the unit multiplies in pairs into float32."""
        pairs = target.tensor_core
        dtypes = frozenset(d for d in (F16, BF16, F32) if (Token(str(d)), Token(str(d)), Token(str(F32))) in pairs)
        return cls(
            unit=target.matrix_unit,
            dtypes=dtypes,
            group_width=target.warp_size,
            threads=threads,
            shared_bytes=target.shared_bytes,
            order=order,
        )

    @property
    def shape(self) -> tuple[int, int, int]:
        """The (rows, columns, depth) of one block product; a unit that is NONE has none."""
        return self.unit.shape or (0, 0, 0)

    @property
    def direct_global(self) -> bool:
        """Whether the unit loads its blocks from device memory: the simdgroup matrix does, and `ldmatrix` does not."""
        return DIRECT_GLOBAL and self.unit is MatrixUnit.SIMDGROUP_8X8

    @property
    def groups(self) -> int:
        """The groups of lanes in a block."""
        return self.threads // self.group_width

    def block(self, kind: RouteKind) -> tuple[int, int, int]:
        """The (rows, columns, depth) one holder keeps as a block: the unit's, or one scalar of a thread."""
        return self.shape if kind is RouteKind.MMA else (1, 1, 1)

    def holders(self, kind: RouteKind) -> int:
        """How many holders of blocks a block of threads has: its groups of lanes, or its threads."""
        return self.groups if kind is RouteKind.MMA else self.threads


@value
class Product:
    """The shape of `acc += lhs @ rhs` and the dtypes of its three tiles."""

    m: int
    n: int
    k: int
    lhs: Dtype
    rhs: Dtype
    acc: Dtype


@node
class Route:
    """What a dot takes, and why: the sentence explain prints beside the dot, and the shape class that decided it."""

    kind: RouteKind
    why: str
    shape: ProductShape | None = None


@value
class Grid:
    """How the holders of a block of threads tile a product: `rows` by `cols` groups of lanes (or threads), each
    owning `tile_rows` by `tile_cols` blocks of the unit (or scalars), which it keeps as accumulators across the k
    loop."""

    rows: int
    cols: int
    tile_rows: int
    tile_cols: int

    @property
    def per_group(self) -> int:
        return self.tile_rows * self.tile_cols


def route_of(product: Product, facts: MatrixFacts) -> Route:
    """The matrix unit when whole blocks of operands the unit takes fold into float32 accumulators, whose blocks tile
    the groups of the block evenly, under the routine reduction order; else the fma fold, with the reason."""
    fold = RouteKind.FMA
    if facts.unit is MatrixUnit.NONE or not facts.dtypes:
        return Route(fold, "this target has no matrix unit product for this dot, so the fma fold computes it")
    um, un, uk = facts.shape
    p = product
    if facts.order is not ReductionOrder.ROUTINE:
        return Route(fold, f"the reduction order is {facts.order}, and the unit sums in its own order")
    if p.lhs not in facts.dtypes or p.rhs != p.lhs:
        takes = " or ".join(sorted(str(d) for d in facts.dtypes))
        return Route(fold, f"the operands are {p.lhs} and {p.rhs}, and this target's unit takes {takes}")
    if p.acc != F32:
        return Route(fold, f"the accumulator is {p.acc}, and the unit accumulates in float32")
    if min(p.m, p.n, p.k) < 1 or p.m < um or p.n < un or p.k < uk:
        why = (
            f"the product {p.m}x{p.n} over k={p.k} is under one {um}x{un}x{uk} block of the unit, so the lanes fold it"
        )
        return Route(fold, why, ProductShape.THIN)
    if p.m % um or p.n % un or p.k % uk:
        why = (
            f"the product {p.m}x{p.n} over k={p.k} is not whole {um}x{un}x{uk} blocks, which need m a multiple of "
            f"{um}, n of {un} and k of {uk}"
        )
        return Route(fold, why, ProductShape.RAGGED)
    if facts.threads % facts.group_width:
        return Route(fold, f"{facts.threads} threads are not whole groups of {facts.group_width} lanes")
    if grid_of(p, facts, RouteKind.MMA) is None:
        why = f"the product's {(p.m // um) * (p.n // un)} blocks do not tile {facts.groups} groups evenly"
        return Route(fold, why, ProductShape.FEW)
    why = f"whole {um}x{un}x{uk} blocks of {p.lhs} operands into float32 accumulators, in groups"
    return Route(RouteKind.MMA, why, ProductShape.WHOLE)


def grid_of(product: Product, facts: MatrixFacts, kind: RouteKind) -> Grid | None:
    """The tiling of the product's blocks over the block's holders that loads the fewest operand blocks for each block
    product (a holder of `tile_rows` by `tile_cols` blocks loads `tile_rows + tile_cols` per k step), the wider tile
    first on a tie."""
    um, un, _ = facts.block(kind)
    blocks_m, blocks_n, groups = product.m // um, product.n // un, facts.holders(kind)
    tilings = [
        Grid(rows=rows, cols=groups // rows, tile_rows=blocks_m // rows, tile_cols=blocks_n // (groups // rows))
        for rows in range(1, groups + 1)
        if groups % rows == 0 and blocks_m % rows == 0 and blocks_n % (groups // rows) == 0
    ]
    return min(tilings, key=lambda g: (g.tile_rows + g.tile_cols, -g.tile_cols), default=None)


def registers_of(product: Product, facts: MatrixFacts) -> Route | None:
    """The register route of a float product whose elements tile the threads evenly, a tile of at most REGISTERS
    scalars a thread; None where the fold of the accumulator tile computes it."""
    grid = grid_of(product, facts, RouteKind.REGISTERS) if product.acc.is_float and product.k >= 1 else None
    if grid is None or grid.per_group > REGISTERS:
        return None
    why = (
        f"each thread keeps {grid.tile_rows}x{grid.tile_cols} scalar accumulators in registers across the k loop, "
        "one fused multiply-add per product, in k order"
    )
    return Route(RouteKind.REGISTERS, why)


def stage_layout(rows: int, cols: int, dtype: Dtype) -> tuple[int, int]:
    """The row stride and the element count of a staged `rows` by `cols` tile of `dtype`: the padded rows of the
    shared layout `plane` infers."""
    layout, _ = plane((rows, cols), dtype.storage_bytes)
    stride = layout.swizzle.row_stride // dtype.storage_bytes
    return stride, rows * stride


@node
class _Stage:
    """A staged operand: its shared pointer and the row stride in elements."""

    ptr: Value
    stride: int


@node
class _Source:
    """Where a product reads the blocks of an operand: a pointer, the elements from one row to the next, the element
    the operand's tile starts at, and the dtype those two and the offsets count in (a stage's are `INDEX`, a tensor's
    are its strides')."""

    ptr: Value
    stride: Value
    base: Value
    dtype: Dtype


@node
class _Origin:
    """The first row and column, in elements, of the blocks one group owns."""

    row: Value
    col: Value


type _StageKey = tuple[str, Dtype, int]


@node
class _Resident:
    """A loop that keeps accumulators in fragments: the carried positions that stay tiles' values, and for each
    accumulator its position and the value its last dot gives the yield."""

    kept: tuple[int, ...]
    chains: tuple[tuple[int, Value], ...]


@node
class _Held:
    """The accumulators of a dot chain across a loop, fragments or scalars by `kind`, in block order (row blocks
    first), with their tiling."""

    frags: tuple[Value, ...]
    grid: Grid
    origin: _Origin
    kind: RouteKind = RouteKind.MMA


class MatrixPass(Pass):
    """Lowers every `tile.dot` of a portable kernel; the kernel stays portable, with staging tile operations for
    `tiles` and group-level fragment operations that are already planned."""

    def run(self, kernel: Kernel, context: Context) -> Kernel:
        order = kernel.contract.reduction_order if kernel.contract is not None else ReductionOrder.ROUTINE
        facts = MatrixFacts.of(context.target, threads=context.threads, order=order)
        return _Lowering(facts).run(kernel)


class _Lowering(Rewriter):
    def __init__(self, facts: MatrixFacts) -> None:
        self.facts = facts
        self.hoisted: list[Op] = []
        self.decisions: list[Decision] = []
        self._stages: dict[_StageKey, Value] = {}
        self._reserved: set[_StageKey] = set()
        self._spent = 0
        self._plans: dict[int, tuple[Product, Route]] = {}
        self._held: dict[Value, _Held] = {}
        self._loops: dict[int, _Resident] = {}
        self._zeros: set[Value] = set()
        self._uses: dict[Value, list[Op]] = {}
        self._defs: dict[Value, Op | None] = {}
        self._constants: dict[Value, bool | int | float | str] = {}
        self._leaves: dict[RouteKind, set[int]] = {RouteKind.MMA: set(), RouteKind.REGISTERS: set()}
        self._from_zero: set[int] = set()
        self._loop_indices: set[Value] = set()
        self._pending: dict[int, _Held] = {}
        self._fact_values: dict[str, Value] = {}
        self._fact_ops: list[Op] = []

    def run(self, kernel: Kernel) -> Kernel:
        self._constants = {r: op.value for op in walk(kernel.body) if isinstance(op, Const) for r in op.results}
        self._zeros = {
            r
            for op in walk(kernel.body)
            if isinstance(op, Fill) and _is_zero(self._constants.get(op.value))
            for r in op.results
        }
        self._uses = uses(kernel)
        self._defs = defs(kernel)
        for loop in (op for op in walk(kernel.body) if isinstance(op, For)):
            start, step = self._constants.get(loop.start), self._constants.get(loop.step)
            if isinstance(start, int) and start >= 0 and isinstance(step, int) and step > 0:
                self._loop_indices.add(loop.body.args[0])
        self._from_zero = {id(op) for op in walk(kernel.body) if isinstance(op, Dot) and op.acc in self._zeros}
        for loop in (op for op in walk(kernel.body) if isinstance(op, For)):
            for j, dots in self._chains(loop, routes=False).items():
                self._from_zero.update(id(dot) for dot in dots)
                for kind, leaving in self._leaves.items():
                    if self._direct_consumer(loop.results[j], kind) is not None:
                        leaving.update(id(dot) for dot in dots)
        lowered = super().run(kernel)
        if not self.decisions:
            return kernel
        body = Region(lowered.body.args, (*self._fact_ops, *self.hoisted, *lowered.body.ops))
        body = _without_dead_fills(body, lowered)
        return replace(lowered, body=body, decisions=(*lowered.decisions, *self.decisions))

    def _fact(self, name: str) -> Value:
        """The target fact `name` as a constant of the top of the kernel, whose provenance is the target."""
        if name not in self._fact_values:
            numbers = dict(zip(("matrix_m", "matrix_n", "matrix_k"), self.facts.shape, strict=True))
            numbers |= {"group_width": self.facts.group_width, "shared_bytes": self.facts.shared_bytes}
            with self.builder.region() as scope:
                self._fact_values[name] = self.builder.fact(name, numbers[name], INDEX)
            self._fact_ops.extend(scope.ops)
        return self._fact_values[name]

    def _times(self, kind: RouteKind, fact: str, count: int) -> Value:
        """`count` multiples of the block extent `fact` of a route, as a value: a target fact of the matrix unit, and
        one for scalars."""
        if kind is not RouteKind.MMA:
            return self._c(count)
        return self._fact(fact) if count == 1 else self.builder.mul(self._fact(fact), self._c(count))

    def visit_Dot(self, op: Dot) -> None:
        product, route = self._plan(op)
        lhs, rhs = self.lookup(op.lhs), self.lookup(op.rhs)
        if (held := self._held.pop(op.acc, None)) is not None:
            frags = self._multiply(op, product, (lhs, rhs), held)
            self._held[op.results[0]] = replace(held, frags=frags)
        elif route.kind.resident:
            self.bind(op.results[0], self._product_tile(op, product, lhs, rhs, route.kind))
        else:
            self.bind(op.results[0], self._fold(product, self.lookup(op.acc), lhs, rhs))

    def _plan(self, op: Dot) -> tuple[Product, Route]:
        """The product of `op` and its route, decided once, with the decision recorded for `explain`."""
        if id(op) in self._plans:
            return self._plans[id(op)]
        acc, lhs, rhs = (_matrix(v, op) for v in (op.acc, op.lhs, op.rhs))
        (m, n), k = acc.shape, lhs.shape[1]
        if lhs.shape != (m, k) or rhs.shape != (k, n):
            raise Refusal(
                "tile.dot", f"the operands {lhs.shape} and {rhs.shape} are not a product into {acc.shape}", op.span
            )
        product = Product(m=m, n=n, k=k, lhs=lhs.dtype, rhs=rhs.dtype, acc=acc.dtype)
        route = route_of(product, self.facts)
        if route.kind is RouteKind.FMA and id(op) in self._from_zero:
            registers = registers_of(product, self.facts)
            if registers is not None and self._fits(product, RouteKind.REGISTERS, self._as_tile(op, registers.kind)):
                route = registers
        tile = self._as_tile(op, route.kind)
        if route.kind is RouteKind.MMA and not self._fits(product, RouteKind.MMA, tile):
            need = self._spent + self._need(product, RouteKind.MMA, tile)[0]
            route = Route(
                RouteKind.FMA,
                f"its stages and product tile need {need} block-shared bytes, and the block has "
                f"{self.facts.shared_bytes}",
            )
        if not self._fits(product, route.kind, tile):
            need = self._spent + self._need(product, route.kind, tile)[0]
            raise Refusal(
                "tile.dot",
                f"its operand stages need {need} block-shared bytes, and the block has {self.facts.shared_bytes}",
                op.span,
            )
        need, keys = self._need(product, route.kind, tile)
        self._spent += need
        self._reserved |= set(keys)
        line = op.span.line if op.span is not None else 0
        what = f"dot ({m}, {n}) at line {line}"
        self.decisions.append(Decision("matrix", what, route.why, op.span, value=route.kind.arithmetic))
        if route.shape is not None:
            unit = "x".join(map(str, self.facts.shape))
            why = f"{m}x{n} over k={k} against the unit's {unit} block"
            self.decisions.append(
                Decision("matrix", f"size class of the dot at line {line}", why, op.span, value=route.shape.value)
            )
        if route.kind is RouteKind.MMA and self.facts.direct_global:
            reads = "device" if self._direct_parts(op) is not None else "stage"
            why = (
                "both operands are whole unit-stride tiles of device memory when they stand inside their tensors, "
                "and the unit loads them there; any other tile is staged"
                if reads == "device"
                else "an operand is not a plain tile of device memory, so the product reads its stages"
            )
            self.decisions.append(Decision("matrix", f"operands of the dot at line {line}", why, op.span, value=reads))
        self._plans[id(op)] = product, route
        return product, route

    def _as_tile(self, op: Dot, kind: RouteKind) -> bool:
        """Whether the result of `op` on the route `kind` is read as a tile, and not stored straight into a tensor."""
        return id(op) not in self._leaves.get(kind, ())

    def _fits(self, product: Product, kind: RouteKind, tile: bool) -> bool:
        return self._spent + self._need(product, kind, tile)[0] <= self.facts.shared_bytes

    def _need(self, product: Product, kind: RouteKind, tile: bool) -> tuple[int, list[_StageKey]]:
        """The new block-shared bytes a product takes, and its stages among them: the operand stages the earlier dots
        do not share, and a product tile of float32 where it runs on the unit and its result is read as a tile."""
        keys = [
            ("lhs", product.lhs, stage_layout(product.m, product.k, product.lhs)[1]),
            ("rhs", product.rhs, stage_layout(product.k, product.n, product.rhs)[1]),
        ]
        new = [key for key in keys if key not in self._reserved]
        need = sum(count * dtype.storage_bytes for _, dtype, count in new)
        if kind.resident and tile:
            need += stage_layout(product.m, product.n, product.acc)[1] * product.acc.storage_bytes
        return need, new

    def _charge(self, nbytes: int, op: Op) -> None:
        """Takes `nbytes` of block-shared memory that no planned dot reserved, or refuses the kernel by name."""
        if self._spent + nbytes > self.facts.shared_bytes:
            raise Refusal(
                "tile.dot",
                f"the accumulator's tile and scratch need {self._spent + nbytes} block-shared bytes, and the block has "
                f"{self.facts.shared_bytes}",
                op.span,
            )
        self._spent += nbytes

    def _shared(self, key: _StageKey | None, dtype: Dtype, count: int) -> Value:
        """A block-shared allocation at the top of the kernel; a keyed one is reused by later dots."""
        if key is not None and key in self._stages:
            return self._stages[key]
        pointer = self.builder.value(PtrType(Space.SHARED, dtype))
        self.hoisted.append(AllocShared(dtype, count, results=(pointer,)))
        if key is not None:
            self._stages[key] = pointer
        return pointer

    def _stage(self, product: Product, lhs: Value, rhs: Value) -> tuple[_Stage, _Stage]:
        """Stores both operand tiles in their stages between two barriers: the first frees the stages from the previous
        product that read them, the second orders the stores before any read."""
        b = self.builder
        stages = []
        b.barrier(BarrierScope.BLOCK)
        for role, dtype, rows, cols, tile in (
            ("lhs", product.lhs, product.m, product.k, lhs),
            ("rhs", product.rhs, product.k, product.n, rhs),
        ):
            stride, count = stage_layout(rows, cols, dtype)
            pointer = self._shared((role, dtype, count), dtype, count)
            view = b.make_view(pointer, (self._c(rows), self._c(cols)), (self._c(stride), self._c(1)), self._c(0))
            zero = self._c(0)
            b.emit(
                TileStore(
                    view,
                    (zero, zero),
                    (rows, cols),
                    (False, False),
                    (None, None),
                    tile,
                    attrs=(("zero_invalid", True),),
                )
            )
            stages.append(_Stage(pointer, stride))
        b.barrier(BarrierScope.BLOCK)
        return stages[0], stages[1]

    def _c(self, number: int) -> Value:
        return self.builder.const(number, INDEX)

    def _origin(self, grid: Grid, kind: RouteKind) -> _Origin:
        """The first row and column of the blocks this holder owns, from its index in the block of threads."""
        b = self.builder
        group = b.index(IndexKind.GROUP_ID if kind is RouteKind.MMA else IndexKind.THREAD_RANK)
        row = self._c(0)
        if grid.rows > 1:
            row = b.mul(b.div(group, self._c(grid.cols)), self._times(kind, "matrix_m", grid.tile_rows))
        col = self._c(0)
        if grid.cols > 1:
            col = b.mul(b.mod(group, self._c(grid.cols)), self._times(kind, "matrix_n", grid.tile_cols))
        return _Origin(row, col)

    def _zeros_held(self, product: Product, kind: RouteKind) -> _Held:
        """The accumulators of a product from zero: fragments of the unit, or scalars of the accumulator's type."""
        grid = grid_of(product, self.facts, kind)
        assert grid is not None, "a resident product has a grid"
        um, un, _ = self.facts.block(kind)
        b = self.builder
        zeros = tuple(
            b.frag_zero(FragRole.C, um, un, F32) if kind is RouteKind.MMA else b.const(0.0, product.acc)
            for _ in range(grid.per_group)
        )
        return _Held(zeros, grid, self._origin(grid, kind), kind)

    def _held_type(self, product: Product, kind: RouteKind) -> FragType | Dtype:
        """The type of one accumulator a loop carries."""
        um, un, _ = self.facts.block(kind)
        return FragType(FragRole.C, um, un, F32) if kind is RouteKind.MMA else product.acc

    def _sources(self, stages: tuple[_Stage, _Stage]) -> tuple[_Source, _Source]:
        """The stages as the sources a product reads."""
        zero = self._c(0)
        return (
            _Source(stages[0].ptr, self._c(stages[0].stride), zero, INDEX),
            _Source(stages[1].ptr, self._c(stages[1].stride), zero, INDEX),
        )

    def _as(self, value: Value, dtype: Dtype) -> Value:
        """`value` counted in `dtype`."""
        return value if value.type == dtype else self.builder.cast(value, dtype)

    def _multiply(self, op: Dot, product: Product, operands: tuple[Value, Value], held: _Held) -> tuple[Value, ...]:
        """The accumulators after the product of `op`."""
        b = self.builder
        grid, origin, frags = held.grid, held.origin, held.frags
        if held.kind is RouteKind.REGISTERS:
            stages = self._stage(product, *operands)
            return self._scalar_products(product, self._sources(stages), held)
        if (parts := self._direct_parts(op)) is None:
            stages = self._stage(product, *operands)
            return self._products(product, self._sources(stages), grid, origin, frags)
        sources, conditions = [], []
        for load, made in parts:
            source, inside = self._device_source(load, made)
            sources.append(source)
            conditions.extend(inside)
        if (condition := _all(b, conditions)) is None:
            return self._products(product, (sources[0], sources[1]), grid, origin, frags)
        with b.if_(condition, [frag.type for frag in frags]) as branch:
            with branch.then():
                branch.yield_(*self._products(product, (sources[0], sources[1]), grid, origin, frags))
            with branch.orelse():
                tiles = (self._reload(parts[0][0]), self._reload(parts[1][0]))
                stages = self._stage(product, *tiles)
                branch.yield_(*self._products(product, self._sources(stages), grid, origin, frags))
        return branch.results

    def _direct_parts(self, op: Dot) -> list[tuple[TileLoad, MakeView]] | None:
        """The tile loads and their views that `op`'s operands are, when the unit reads them from device memory: each a
        whole load of a two-axis view in global memory, with starts that are never negative. None otherwise."""
        if not self.facts.direct_global:
            return None
        parts = []
        for operand in (op.lhs, op.rhs):
            load = self._defs.get(operand)
            made = self._defs.get(load.view) if isinstance(load, TileLoad) else None
            if not (isinstance(load, TileLoad) and isinstance(made, MakeView) and len(made.strides) == 2):
                return None
            kind = load.view.type
            if not (isinstance(kind, ViewType) and kind.space is Space.GLOBAL) or any(load.squeezed):
                return None
            if not all(self._nonnegative(start) for start in load.starts):
                return None
            parts.append((load, made))
        return parts

    def _device_source(self, load: TileLoad, made: MakeView) -> tuple[_Source, list[Value]]:
        """The source of a tile load read in place, and what must hold for it: the whole tile stands inside the view's
        extents and the load's stops, and the columns are unit stride."""
        b = self.builder
        wide = self.lookup(made.strides[0]).type
        assert isinstance(wide, Dtype), "a tensor's strides are scalars"
        base, row_stride, column_stride = (self._as(self.lookup(v), wide) for v in (made.offset, *made.strides))
        first, second = (self._as(self.lookup(start), wide) for start in load.starts)
        inside = []
        for axis, start in enumerate((first, second)):
            for limit in self._limits(load, made, axis, lambda v: self._as(v, wide)):
                inside.append(b.binary(Arith.LE, b.add(start, b.const(load.extents[axis], wide)), limit))
        if self._constants.get(made.strides[1]) != 1:
            inside.append(b.eq(column_stride, b.const(1, wide)))
        place = b.add(b.add(base, b.mul(first, row_stride)), second)
        return _Source(self.lookup(made.ptr), row_stride, place, wide), inside

    def _reload(self, load: TileLoad) -> Value:
        """A tile load of the same tile as `load`, made where it is used."""
        return self.builder.tile_load(
            self.lookup(load.view),
            [self.lookup(start) for start in load.starts],
            load.extents,
            load.squeezed,
            [None if bound is None else self.lookup(bound) for bound in load.bounds],
        )

    def _products(
        self, product: Product, sources: tuple[_Source, _Source], grid: Grid, origin: _Origin, frags: tuple[Value, ...]
    ) -> tuple[Value, ...]:
        """The k loop of one group: each step loads the operand blocks its fragments read, each once, and multiplies
        them into the fragments, which the loop carries."""
        b, (um, un, uk) = self.builder, self.facts.shape
        lhs, rhs = sources
        unit = RouteKind.MMA
        rows = [
            origin.row if i == 0 else b.add(origin.row, self._times(unit, "matrix_m", i)) for i in range(grid.tile_rows)
        ]
        cols = [
            origin.col if j == 0 else b.add(origin.col, self._times(unit, "matrix_n", j)) for j in range(grid.tile_cols)
        ]
        a_base = [b.add(lhs.base, b.mul(self._as(row, lhs.dtype), lhs.stride)) for row in rows]
        b_base = [b.add(rhs.base, self._as(col, rhs.dtype)) for col in cols]
        with b.for_(
            Level.SERIAL, self._c(0), self._c(product.k), self._fact("matrix_k"), inits=frags, name="k"
        ) as loop:
            a_blocks = [
                b.frag_load(lhs.ptr, b.add(base, self._as(loop.index, lhs.dtype)), lhs.stride, FragRole.A, um, uk)
                for base in a_base
            ]
            b_offset = b.mul(self._as(loop.index, rhs.dtype), rhs.stride)
            b_blocks = [b.frag_load(rhs.ptr, b.add(b_offset, base), rhs.stride, FragRole.B, uk, un) for base in b_base]
            updated = [
                b.mma(a_blocks[i], b_blocks[j], loop.carried[i * grid.tile_cols + j])
                for i in range(grid.tile_rows)
                for j in range(grid.tile_cols)
            ]
            loop.yield_(*updated)
        return loop.results

    def _materialize(self, product: Product, held: _Held, *, reserved: bool, op: Op) -> Value:
        """The tile of the accumulators, through a tile in shared memory: each holder stores its blocks, a barrier
        orders them, and the tile is read back."""
        b = self.builder
        m, n, kind = product.m, product.n, held.kind
        dtype = F32 if kind is RouteKind.MMA else product.acc
        stride, count = stage_layout(m, n, dtype)
        if not reserved:
            self._charge(count * dtype.storage_bytes, op)
        pointer = self._shared(None, dtype, count)
        grid, origin = held.grid, held.origin
        row_base = b.mul(origin.row, self._c(stride))
        for i in range(grid.tile_rows):
            for j in range(grid.tile_cols):
                offset = b.add(
                    b.add(row_base, self._times(kind, "matrix_m", i * stride)),
                    b.add(origin.col, self._times(kind, "matrix_n", j)),
                )
                value = held.frags[i * grid.tile_cols + j]
                if kind is RouteKind.MMA:
                    b.frag_store(value, pointer, offset, self._c(stride))
                else:
                    b.store(pointer, offset, value)
        b.barrier(BarrierScope.BLOCK)
        view = b.make_view(pointer, (self._c(m), self._c(n)), (self._c(stride), self._c(1)), self._c(0))
        return b.tile_load(view, (self._c(0), self._c(0)), (m, n))

    def _product_tile(self, op: Dot, product: Product, lhs: Value, rhs: Value, kind: RouteKind) -> Value:
        """`acc + lhs @ rhs` for an accumulator that does not stay with its holders: the product runs from zero
        accumulators and passes through a shared tile, which is added to the accumulator. Where the accumulator is
        zero, as the register route's always is, the product is the result."""
        zeros = self._zeros_held(product, kind)
        held = replace(zeros, frags=self._multiply(op, product, (lhs, rhs), zeros))
        tile = self._materialize(product, held, reserved=self._as_tile(op, kind), op=op)
        return tile if op.acc in self._zeros else self.builder.add(self.lookup(op.acc), tile)

    def visit_For(self, op: For) -> None:
        chains = self._chains(op)
        if not chains:
            return self.copy(op)
        b = self.builder
        kept = [j for j in range(len(op.inits)) if j not in chains]
        origins: dict[int, _Held] = {}
        types: dict[int, FragType | Dtype] = {}
        for j, dots in chains.items():
            product, route = self._plan(dots[0])
            origins[j] = self._zeros_held(product, route.kind)
            types[j] = self._held_type(product, route.kind)
        frag_args = {j: tuple(b.value(types[j]) for _ in held.frags) for j, held in origins.items()}
        args = (op.body.args[0], *(op.body.args[1 + j] for j in kept), *(a for j in chains for a in frag_args[j]))
        yield_op = op.body.ops[-1]
        assert isinstance(yield_op, Yield), "a loop that carries values ends in a yield"
        self._loops[id(yield_op)] = _Resident(tuple(kept), tuple((j, yield_op.values[j]) for j in chains))
        for j, held in origins.items():
            self._held[op.body.args[1 + j]] = replace(held, frags=frag_args[j])
        with b.region(args) as scope:
            for inner in op.body.ops:
                self.visit(inner)
        self._loops.pop(id(yield_op))
        kept_results = tuple(b.value(op.results[j].type, op.results[j].name) for j in kept)
        frag_results = {j: tuple(b.value(types[j]) for _ in held.frags) for j, held in origins.items()}
        inits = (
            *(self.lookup(op.inits[j]) for j in kept),
            *(f for j in chains for f in origins[j].frags),
        )
        results = (*kept_results, *(f for j in chains for f in frag_results[j]))
        b.emit(
            For(
                op.level,
                self.lookup(op.start),
                self.lookup(op.stop),
                self.lookup(op.step),
                inits,
                scope.region,
                results=results,
                span=op.span,
            )
        )
        for j, result in zip(kept, kept_results, strict=True):
            self.bind(op.results[j], result)
        for j, dots in chains.items():
            product, _ = self._plan(dots[0])
            held = replace(origins[j], frags=frag_results[j])
            um, un, _ = self.facts.block(held.kind)
            if held.kind is RouteKind.MMA:
                frame = f"{held.grid.per_group} fragments of {um}x{un} a group"
                why = "every dot takes the matrix unit, and each group keeps its blocks across the k loop"
            else:
                frame = f"{held.grid.tile_rows}x{held.grid.tile_cols} scalars a thread"
                why = "every dot takes the register route, and each thread keeps its scalars across the k loop"
            if (store := self._direct_consumer(op.results[j], held.kind)) is not None:
                self._pending[id(store)] = held
                why += ", and leave by a store into the tensor"
            else:
                tile = self._materialize(product, held, reserved=self._as_tile(dots[0], held.kind), op=op)
                self.bind(op.results[j], tile)
            name = op.results[j].name or str(op.results[j])
            self.decisions.append(Decision("matrix", f"accumulator {name}", why, op.span, value=frame))

    def visit_Yield(self, op: Yield) -> None:
        if (loop := self._loops.get(id(op))) is None:
            return self.copy(op)
        kept = [self.lookup(op.values[j]) for j in loop.kept]
        frags = [f for _, last in loop.chains for f in self._held.pop(last).frags]
        self.builder.yield_(*kept, *frags)

    def _chains(self, op: For, *, routes: bool = True) -> dict[int, tuple[Dot, ...]]:
        """The carried accumulators of a serial loop that stay with their holders: each starts as a zero fill, is read
        only by a chain of dots in the loop body, and reaches the yield through the chain's last dot, every dot of
        which takes one resident route (`routes` False asks the shape of the chains alone, before any route is
        decided)."""
        body = op.body
        if op.level is not Level.SERIAL or not body.ops or not isinstance(yield_op := body.ops[-1], Yield):
            return {}
        producers = {r: o for o in body.ops for r in o.results}
        found: dict[int, tuple[Dot, ...]] = {}
        for j, init in enumerate(op.inits):
            dots: list[Dot] = []
            carried = yield_op.values[j]
            while init in self._zeros and isinstance(dot := producers.get(carried), Dot):
                dots.append(dot)
                carried = dot.acc
            if not dots or carried is not body.args[1 + j]:
                continue
            chain = tuple(reversed(dots))
            readers = [[chain[0]], *([chain[i + 1]] for i in range(len(chain) - 1)), [yield_op]]
            values = [body.args[1 + j], *(d.results[0] for d in chain)]
            sole = all(
                len(self._uses.get(v, [])) == 1 and self._uses[v][0] is reader[0]
                for v, reader in zip(values, readers, strict=True)
            )
            kinds = {self._plan(d)[1].kind for d in chain} if sole and routes else set()
            if sole and (not routes or (len(kinds) == 1 and kinds.pop().resident)):
                found[j] = chain
        return found

    def _direct_consumer(self, result: Value, kind: RouteKind) -> TileStore | None:
        """The tile store that is the only reader of the accumulator `result` and takes the whole tile into a tensor
        of its type, which the accumulators of `kind` can leave for with no tile in between: fragments into a matrix,
        scalars into two axes of a tensor of any rank."""
        readers = self._uses.get(result, [])
        if len(readers) != 1 or not isinstance(store := readers[0], TileStore) or store.value is not result:
            return None
        made, tile = self._defs.get(store.view), result.type
        if not (isinstance(made, MakeView) and isinstance(tile, TileType)):
            return None
        kept = tuple(extent for extent, squeezed in zip(store.extents, store.squeezed, strict=True) if not squeezed)
        plane = len(made.strides) == 2 and not any(store.squeezed)
        if element(store.view.type) != tile.dtype or kept != tile.shape or not (plane or kind is RouteKind.REGISTERS):
            return None
        if kind is RouteKind.MMA and not all(self._nonnegative(start) for start in store.starts):
            return None
        return store

    def visit_TileStore(self, op: TileStore) -> None:
        if (held := self._pending.pop(id(op), None)) is None:
            return self.copy(op)
        if held.kind is RouteKind.REGISTERS:
            self._leave_scalars(op, held)
        else:
            self._leave(op, held)

    def _leave_scalars(self, op: TileStore, held: _Held) -> None:
        """The scalars of `held` stored by `op` straight into their tensor, each where it lies inside: the store's two
        kept axes take the thread's rows and columns, and an axis it names by one index takes that index."""
        b = self.builder
        made = self._defs[op.view]
        assert isinstance(made, MakeView), "a direct consumer stores into a view"
        ptr = self.lookup(made.ptr)
        wide = self.lookup(made.strides[0]).type
        assert isinstance(wide, Dtype), "a tensor's strides are scalars"

        def widen(value: Value) -> Value:
            return value if value.type == wide else b.cast(value, wide)

        axes = range(len(made.strides))
        rows, cols = (axis for axis in axes if not op.squeezed[axis])
        starts = [widen(self.lookup(op.starts[axis])) for axis in axes]
        strides = [widen(self.lookup(made.strides[axis])) for axis in axes]
        limits = [self._limits(op, made, axis, widen) for axis in axes]
        zero, one = b.const(0, wide), b.const(1, wide)

        def inside(axis: int, index: Value) -> list[Value]:
            """What keeps `index` inside `axis`: below each limit, and from 0 where the start can be negative."""
            below = [b.binary(Arith.LE, b.add(index, one), limit) for limit in limits[axis]]
            return below if self._nonnegative(op.starts[axis]) else [b.binary(Arith.GE, index, zero), *below]

        fixed = [axis for axis in axes if op.squeezed[axis]]
        base = widen(self.lookup(made.offset))
        for axis in fixed:
            base = b.add(base, b.mul(starts[axis], strides[axis]))
        named = _all(b, [condition for axis in fixed for condition in inside(axis, starts[axis])])
        row = b.add(starts[rows], widen(held.origin.row))
        col = b.add(starts[cols], widen(held.origin.col))
        with self._when(named):
            for i in range(held.grid.tile_rows):
                r = b.add(row, b.const(i, wide)) if i else row
                in_rows = inside(rows, r)
                along = b.add(base, b.mul(r, strides[rows]))
                for j in range(held.grid.tile_cols):
                    c = b.add(col, b.const(j, wide)) if j else col
                    in_cols = inside(cols, c)
                    with self._when(_all(b, [*in_rows, *in_cols])):
                        b.store(ptr, b.add(along, b.mul(c, strides[cols])), held.frags[i * held.grid.tile_cols + j])

    def _leave(self, op: TileStore, held: _Held) -> None:
        """The accumulator fragments of `held` stored by `op` straight into their tensor, a block at a time."""
        b, (um, un, _) = self.builder, self.facts.shape
        made = self._defs[op.view]
        assert isinstance(made, MakeView), "a direct consumer stores into a view"
        ptr = self.lookup(made.ptr)
        wide = self.lookup(made.strides[0]).type
        assert isinstance(wide, Dtype), "a tensor's strides are scalars"

        def widen(value: Value) -> Value:
            return value if value.type == wide else b.cast(value, wide)

        base = widen(self.lookup(made.offset))
        stride0, stride1 = (widen(self.lookup(s)) for s in made.strides)

        def number(count: int) -> Value:
            return b.const(count, wide)

        limits = [self._limits(op, made, axis, widen) for axis in range(2)]
        unit_stride = self._constants.get(made.strides[1]) == 1
        row = b.add(widen(self.lookup(op.starts[0])), widen(held.origin.row))
        col = b.add(widen(self.lookup(op.starts[1])), widen(held.origin.col))
        group = b.index(IndexKind.GROUP_ID)
        scratch = None
        for i in range(held.grid.tile_rows):
            for j in range(held.grid.tile_cols):
                frag = held.frags[i * held.grid.tile_cols + j]
                r = b.add(row, number(i * um)) if i else row
                c = b.add(col, number(j * un)) if j else col
                offset = b.add(b.add(base, b.mul(r, stride0)), b.mul(c, stride1))
                whole = [
                    *(b.binary(Arith.LE, b.add(r, number(um)), limit) for limit in limits[0]),
                    *(b.binary(Arith.LE, b.add(c, number(un)), limit) for limit in limits[1]),
                    *([] if unit_stride else [b.eq(stride1, number(1))]),
                ]
                inside = _all(b, whole)
                if inside is None:
                    b.frag_store(frag, ptr, offset, stride0)
                    continue
                if scratch is None:
                    groups = self.facts.groups
                    self._charge(groups * um * un * F32.storage_bytes, op)
                    scratch = self._shared(("scratch", F32, groups * um * un), F32, groups * um * un)
                with b.if_(inside) as branch:
                    with branch.then():
                        b.frag_store(frag, ptr, offset, stride0)
                    with branch.orelse():
                        self._edge(frag, (r, c), (ptr, base, stride0, stride1), limits, scratch, group, wide)

    @contextmanager
    def _when(self, condition: Value | None) -> Generator[None]:
        """Build the block under `condition`, or as it stands where there is none."""
        if condition is None:
            yield
            return
        with self.builder.if_(condition) as branch, branch.then():
            yield

    def _scalar_products(self, product: Product, sources: tuple[_Source, _Source], held: _Held) -> tuple[Value, ...]:
        """The k loop of one thread on the register route: each step loads the elements of column k of the left stage
        and of row k of the right one that its scalars read, each once, and adds their products to the scalars the
        loop carries, one fused multiply-add each."""
        b, (lhs, rhs), grid, origin = self.builder, sources, held.grid, held.origin
        rows = [origin.row if i == 0 else b.add(origin.row, self._c(i)) for i in range(grid.tile_rows)]
        cols = [origin.col if j == 0 else b.add(origin.col, self._c(j)) for j in range(grid.tile_cols)]
        a_base = [b.add(lhs.base, b.mul(self._as(row, lhs.dtype), lhs.stride)) for row in rows]
        b_base = [b.add(rhs.base, self._as(col, rhs.dtype)) for col in cols]
        with b.for_(Level.SERIAL, self._c(0), self._c(product.k), self._c(1), inits=held.frags, name="k") as loop:
            left = [
                self._as(b.load(lhs.ptr, b.add(base, self._as(loop.index, lhs.dtype))), product.acc) for base in a_base
            ]
            b_offset = b.mul(self._as(loop.index, rhs.dtype), rhs.stride)
            right = [self._as(b.load(rhs.ptr, b.add(b_offset, base)), product.acc) for base in b_base]
            loop.yield_(
                *(
                    b.math(Fn.FMA, left[i], right[j], loop.carried[i * grid.tile_cols + j])
                    for i in range(grid.tile_rows)
                    for j in range(grid.tile_cols)
                )
            )
        return loop.results

    def _limits(
        self, op: TileStore | TileLoad, made: MakeView, axis: int, widen: Callable[[Value], Value]
    ) -> list[Value]:
        """What an element of `axis` must stay below to be stored: the view's own extent, unless the tile is known to
        lie inside it, and the stop of a bounded slice. This is the rule the tile store lowering applies."""
        found = []
        start, whole = self._constants.get(op.starts[axis]), self._constants.get(made.extents[axis])
        known = isinstance(start, int) and isinstance(whole, int) and start >= 0 and start + op.extents[axis] <= whole
        if not known:
            found.append(widen(self.lookup(made.extents[axis])))
        if (stop := op.bounds[axis]) is not None:
            found.append(widen(self.lookup(stop)))
        return found

    def _nonnegative(self, value: Value) -> bool:
        """Whether a tile start is never negative: a non-negative constant, an index of the launch, an extent of a
        tensor, or such terms added, multiplied, divided, taken modulo or cast."""
        if value in self._loop_indices:
            return True
        match self._defs.get(value):
            case Const(value=number):
                return isinstance(number, int) and number >= 0
            case Index() | ViewDim():
                return True
            case Binary(op=Arith.ADD | Arith.MUL | Arith.DIV | Arith.MOD, lhs=lhs, rhs=rhs):
                return self._nonnegative(lhs) and self._nonnegative(rhs)
            case Cast(x=x):
                return self._nonnegative(x)
            case _:
                return False

    def _edge(
        self,
        frag: Value,
        origin: tuple[Value, Value],
        tensor: tuple[Value, Value, Value, Value],
        limits: list[list[Value]],
        scratch: Value,
        group: Value,
        wide: Dtype,
    ) -> None:
        """One block through the scratch block of its group: the unit stores it there, and each lane then stores the
        elements it holds that lie inside the tensor. The group's barriers order the scratch block's reuse."""
        b, (um, un, _) = self.builder, self.facts.shape
        r, c = origin
        ptr, base, stride0, stride1 = tensor
        width = self.facts.group_width
        mine = b.mul(group, self._c(um * un))
        b.frag_store(frag, scratch, mine, self._c(un))
        b.barrier(BarrierScope.GROUP)
        lane = b.index(IndexKind.LANE_ID)
        with b.for_(Level.ELEMENTS, self._c(0), self._c(um * un // width), name="e") as loop:
            position = b.add(b.mul(loop.index, self._c(width)), lane)
            value = b.load(scratch, b.add(mine, position))
            dr = b.cast(b.div(position, self._c(un)), wide)
            dc = b.cast(b.mod(position, self._c(un)), wide)
            ar, ac = b.add(r, dr), b.add(c, dc)
            inside = [*(b.lt(ar, limit) for limit in limits[0]), *(b.lt(ac, limit) for limit in limits[1])]
            index = b.add(b.add(base, b.mul(ar, stride0)), b.mul(ac, stride1))
            if (guard := _all(b, inside)) is None:
                b.store(ptr, index, value)
            else:
                with b.if_(guard) as branch, branch.then():
                    b.store(ptr, index, value)
        b.barrier(BarrierScope.GROUP)

    def _fold(self, product: Product, acc: Value, lhs: Value, rhs: Value) -> Value:
        """`acc + lhs @ rhs` with one fused multiply-add per product, in k order: the k loop carries the accumulator
        tile, and each step multiplies the broadcast column k of the left stage by the broadcast row k of the right."""
        b, m, n = self.builder, product.m, product.n
        left, right = self._stage(product, lhs, rhs)
        tile = TileType(product.acc, (m, n))
        zero = self._c(0)
        with b.for_(Level.SERIAL, zero, self._c(product.k), self._c(1), inits=(acc,), name="k") as loop:
            k = loop.index
            column = b.make_view(left.ptr, (self._c(m), self._c(n)), (self._c(left.stride), self._c(0)), k)
            row = b.make_view(
                right.ptr, (self._c(m), self._c(n)), (self._c(0), self._c(1)), b.mul(k, self._c(right.stride))
            )
            a = self._widen(b.tile_load(column, (zero, zero), (m, n)), tile)
            r = self._widen(b.tile_load(row, (zero, zero), (m, n)), tile)
            if product.acc.is_float:
                updated = b.math(Fn.FMA, a, r, loop.carried[0])
            else:
                updated = b.binary(Arith.WADD, loop.carried[0], b.binary(Arith.WMUL, a, r))
            loop.yield_(updated)
        return loop.results[0]

    def _widen(self, operand: Value, tile: TileType) -> Value:
        """`operand` as the accumulator's dtype."""
        return operand if operand.type == tile else self.builder.cast(operand, tile)


def _all(b: Builder, conditions: list[Value]) -> Value | None:
    """The conjunction of `conditions`, or None when there are none."""
    held = None
    for condition in conditions:
        held = condition if held is None else b.binary(Arith.LAND, held, condition)
    return held


def _matrix(operand: Value, op: Dot) -> TileType:
    """The tile type of an operand of `op`, which must have two axes."""
    if not isinstance(tile := operand.type, TileType) or len(tile.shape) != 2:
        raise Refusal("tile.dot", f"a product over {operand.type}, and the unit takes tiles of two axes", op.span)
    return tile


def _without_dead_fills(body: Region, kernel: Kernel) -> Region:
    """`body` without the fills and tile loads nothing reads: the zero fill of an accumulator that now lives in
    fragments, and the loads of an operand the unit reads in place."""
    read = {v for op in kernel_ops(replace(kernel, body=body)) for v in op.operands()}

    def keep(region: Region) -> Region:
        ops = (
            op.map_regions(keep)
            for op in region.ops
            if not isinstance(op, Fill | TileLoad) or read.intersection(op.results)
        )
        return replace(region, ops=tuple(ops))

    return keep(body)


def _is_zero(constant: bool | int | float | str | None) -> bool:
    """Whether a constant is a positive zero, which a fill starts an accumulator from."""
    return isinstance(constant, int | float) and constant == 0 and math.copysign(1.0, constant) > 0
