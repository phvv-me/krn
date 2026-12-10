import math
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from enum import StrEnum, auto

from krn._internals.dataclass import node, value
from krn.compiler.contract import ReductionOrder
from krn.compiler.dtypes import BF16, F4E2M1, F16, F32, Dtype, fp
from krn.compiler.ir import Fn
from krn.compiler.ir import Op as Arith
from krn.compiler.matrix import plane
from krn.compiler.narrow import FORMATS, NAMES
from krn.errors import TargetError
from krn.facts.targets import Dtype as Token
from krn.facts.targets import Feature, MatrixUnit, ScaledMatrix, Target, all_targets

from ..builder import Builder, Rewriter
from ..context import Context, Pass, Refusal
from ..ops import (
    AllocShared,
    BarrierScope,
    Binary,
    Cast,
    CastKind,
    Const,
    Dot,
    Fill,
    For,
    Index,
    IndexKind,
    Intrinsic,
    MakeView,
    Op,
    Scaled,
    TileLoad,
    TileStore,
    Transpose,
    ViewDim,
    Yield,
)
from ..regions import Decision, Kernel, Region, defs, kernel_ops, uses, walk
from ..types import INDEX, FragRole, FragType, Level, PtrType, Space, TileType, ViewType, element
from ..values import Value

DIRECT_GLOBAL = False
REGISTERS = 64  # the accumulators one thread keeps across a k loop, at most
UNIT_TYPES = (F16, BF16, F32)
NARROW_FLOATS = (fp(4, 3), fp(5, 2), fp(3, 2), fp(2, 3), F4E2M1)  # e4m3, e5m2, e3m2, e2m3 and e2m1
TOKENS = {Token(str(dtype)): dtype for dtype in (*UNIT_TYPES, *NARROW_FLOATS)}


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
    the reduction order). Each is a `target` constant of the planned text where an operation reads it. `first_unit`
    is the one launch fact: the pointer and the two strides of each matrix that steps one element along its first
    axis."""

    unit: MatrixUnit
    dtypes: frozenset[Dtype]
    depths: frozenset[tuple[Dtype, Dtype, int]]
    instructions: frozenset[tuple[Dtype, Dtype, str]]
    scaled: frozenset[tuple[Dtype, Dtype, ScaledMatrix]]
    group_width: int
    threads: int
    shared_bytes: int
    order: ReductionOrder
    arch: str
    async_copy: bool
    column_pairs: bool
    converting_store: bool
    fragment_converts: bool
    first_unit: frozenset[tuple[Value, ...]] = frozenset()

    @classmethod
    def of(cls, target: Target, *, threads: int, order: ReductionOrder) -> MatrixFacts:
        """The matrix facts of `target`: the dtypes are the floats the unit multiplies in pairs into float32, and each
        pair has the depth of the one instruction that multiplies it, which is its own for the narrow floats."""
        pairs = target.tensor_core
        dtypes = frozenset(d for d in UNIT_TYPES if (Token(str(d)), Token(str(d)), Token.F32) in pairs)
        found = [(TOKENS[a], TOKENS[b]) for a, b, acc in pairs if acc is Token.F32 and a in TOKENS and b in TOKENS]
        return cls(
            unit=target.matrix_unit,
            dtypes=dtypes,
            depths=frozenset((a, b, target.matrix_depth(Token(str(a)), Token(str(b))) or 0) for a, b in found),
            instructions=frozenset(
                (a, b, target.matrix_instruction(Token(str(a)), Token(str(b))) or "") for a, b in found
            ),
            scaled=frozenset(
                (a, b, form) for a, b in found for form in target.matrix_scalings(Token(str(a)), Token(str(b)))
            ),
            group_width=target.warp_size,
            threads=threads,
            shared_bytes=target.shared_bytes,
            order=order,
            arch=target.arch,
            async_copy=target.has(Feature.ASYNC_COPY),
            column_pairs=target.bytes_ldmatrix,
            converting_store=target.vendor in ("nv", "apple"),
            fragment_converts=target.vendor == "nv",
        )

    @property
    def shape(self) -> tuple[int, int, int]:
        """The (rows, columns, depth) of one block product of the unit's own types; a unit that is NONE has none."""
        return self.unit.shape or (0, 0, 0)

    def depth(self, lhs: Dtype, rhs: Dtype) -> int | None:
        """The depth of the one instruction that multiplies `lhs` by `rhs`, None where the unit takes no such pair."""
        return next((depth for a, b, depth in self.depths if (a, b) == (lhs, rhs)), None)

    def instruction(self, lhs: Dtype, rhs: Dtype) -> str:
        """The instruction that multiplies `lhs` by `rhs` as its vendor writes it; empty where the target names none."""
        return next((text for a, b, text in self.instructions if (a, b) == (lhs, rhs)), "")

    def scalings(self, lhs: Dtype, rhs: Dtype) -> list[ScaledMatrix]:
        """The block-scaled instructions that multiply `lhs` by `rhs`, by the run of k a scale covers, then by depth."""
        forms = (form for a, b, form in self.scaled if (a, b) == (lhs, rhs))
        return sorted(forms, key=lambda form: (form.run, form.depth))

    def scaled_form(self, product: Product) -> ScaledMatrix | None:
        """The instruction that multiplies a product with its scales: of those that take scales of its type over runs
        of that length, the deepest that divides its k, or the shallowest where none does (its block is then what the
        refusal names). None where the product has no scales or the unit no such instruction."""
        if product.scale is None or product.k % product.runs:
            return None
        wanted = (FORMATS.get(product.scale), product.k // product.runs)
        forms = [form for form in self.scalings(product.lhs, product.rhs) if (form.scale, form.run) == wanted]
        whole = [form for form in forms if not product.k % form.depth]
        return whole[-1] if whole else next(iter(forms), None)

    def depth_of(self, product: Product) -> int | None:
        """The depth of the one instruction that multiplies a product: the block-scaled one's where it has scales the
        unit takes, else the depth of its pair of types, None where the unit takes no such pair."""
        form = self.scaled_form(product)
        return self.depth(product.lhs, product.rhs) if form is None else form.depth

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
    """The shape of `acc += lhs @ rhs` and the dtypes of its three tiles. A block-scaled product has `runs` scales of
    the type `scale` a row of its left operand and a column of its right, which it reads as the (n, k) tile of the
    weights."""

    m: int
    n: int
    k: int
    lhs: Dtype
    rhs: Dtype
    acc: Dtype
    runs: int = 0
    scale: Dtype | None = None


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
    um, un, _ = facts.shape
    p = product
    if facts.order is not ReductionOrder.ROUTINE:
        return Route(fold, f"the reduction order is {facts.order}, and the unit sums in its own order")
    if (uk := facts.depth_of(p)) is None:
        takes = " or ".join(sorted({str(a) for a, b, _ in facts.depths if a == b}))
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
    if facts.column_pairs and p.rhs in NARROW_FLOATS and p.n % 16:
        why = (
            f"the product {p.m}x{p.n} over k={p.k} has n not a multiple of 16, and the unit loads the bytes of its "
            "right operand 16 columns at a time"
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
    """A staged operand: its shared pointer and the row stride in elements. A `crossed` stage holds the operand's
    transpose, as memory holds a tensor that steps one element along its first axis."""

    ptr: Value
    stride: int
    crossed: bool = False


@node
class _Source:
    """Where a product reads the blocks of an operand: a pointer, the elements from one row to the next, the element
    the operand's tile starts at, and the dtype those two and the offsets count in (a stage's are `INDEX`, a tensor's
    are its strides'). A `crossed` source holds the operand's transpose, which the unit reads transposed."""

    ptr: Value
    stride: Value
    base: Value
    dtype: Dtype
    crossed: bool = False


@node
class _Origin:
    """The first row and column, in elements, of the blocks one group owns."""

    row: Value
    col: Value


type _StageKey = tuple[str, Dtype, int]


@node
class _Ring:
    """The stages of the one product of a staged loop: `stages` slots for each tile `loads` reads from device memory,
    in the tile's stored type. Each step queues the asynchronous copies of the step `stages - 1` ahead into the slot
    the step before it read, multiplies from its own slot while they travel, then waits for the next step's copies
    and synchronizes the block once. `made` is what a step ahead computes from its counter (scalar arithmetic and the
    loads); `late` is what happens to the loaded tiles before the product (conversions). `direct` names, for each
    operand, the load whose slot the product reads as it is, or None for an operand that is converted first: a step
    converts that one from its slot into the product's ordinary operand stage.

    A target with no asynchronous copy takes a `registers` ring of two stages, one for each operand of the product in
    the type the product computes in: a step loads the next step's tiles into registers, multiplies from its own
    slot while they travel, then converts and stores them into the other slot, and synchronizes the block once."""

    loop: For
    stages: int
    step: int
    product: Product
    operands: tuple[Value, Value]
    made: tuple[Op, ...]
    late: tuple[Op, ...]
    loads: tuple[TileLoad, ...]
    slots: tuple[_Stage, ...]
    counts: tuple[int, ...]
    direct: tuple[int | None, int | None]
    registers: bool = False


@node
class _Ahead:
    """What a `registers` ring's step holds in registers while its product runs: the next step's two operand tiles,
    and the slot of the step that reads them."""

    tiles: tuple[Value, Value]
    slot: Value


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


@node
class _Scaling:
    """The operands of a block-scaled dot, by the values of the kernel it was captured as: the codes and the scales of
    the left tile, and the same of the right one, the (n, k) tile of the weights that the dot reads transposed."""

    a_codes: Value
    a_scales: Value
    w_codes: Value
    w_scales: Value


class MatrixPass(Pass):
    """Lowers every `tile.dot` of a portable kernel; the kernel stays portable, with staging tile operations for
    `tiles` and group-level fragment operations that are already planned."""

    @staticmethod
    def _first_unit(kernel: Kernel, context: Context) -> frozenset[tuple[Value, ...]]:
        """The pointer and the two strides of each launch matrix that steps one element along its first axis."""
        params = {param.name: param for param in kernel.params}
        found = ([each.name, f"{each.name}_s0", f"{each.name}_s1"] for each in context.facts if each.unit == 0)
        return frozenset(tuple(params[name] for name in names) for names in found if params.keys() >= set(names))

    def run(self, kernel: Kernel, context: Context) -> Kernel:
        order = kernel.contract.reduction_order if kernel.contract is not None else ReductionOrder.ROUTINE
        facts = MatrixFacts.of(context.target, threads=context.threads, order=order)
        return _Lowering(replace(facts, first_unit=self._first_unit(kernel, context))).run(kernel)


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
        self._rings: dict[int, _Ring] = {}
        self._fact_values: dict[str, Value] = {}
        self._fact_ops: list[Op] = []
        self._scaled: dict[int, _Scaling] = {}
        self._folded: set[int] = set()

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
        for dot in (op for op in walk(kernel.body) if isinstance(op, Dot)):
            if (scaling := self._scaling_of(dot)) is not None:
                self._scaled[id(dot)] = scaling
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

    def _depth(self, product: Product) -> Value:
        """The depth of the instruction that multiplies the product's operands, as a target fact: `matrix_k` for the
        unit's own types, and `matrix_k32` or `matrix_k64` for the narrow floats that take 32 or 64 of k an
        instruction."""
        depth = self.facts.depth_of(product) or self.facts.shape[2]
        if depth == self.facts.shape[2]:
            return self._fact("matrix_k")
        if (name := f"matrix_k{depth}") not in self._fact_values:
            with self.builder.region() as scope:
                self._fact_values[name] = self.builder.fact(name, depth, INDEX)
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
        scaling = self._scaled.get(id(op))
        scales = None if scaling is None else _matrix(scaling.a_scales, op)
        product = Product(m=m, n=n, k=k, lhs=lhs.dtype, rhs=rhs.dtype, acc=acc.dtype)
        if scales is not None:
            product = replace(product, runs=scales.shape[1], scale=scales.dtype)
        route = route_of(product, self.facts)
        if scaling is not None:
            self._admit_scaled(op, product, route)
        through = None if route.kind is RouteKind.MMA or scaling is not None else self._unit_type(product)
        if through is not None:
            widened = replace(product, lhs=through, rhs=through)
            if (taken := route_of(widened, self.facts)).kind is RouteKind.MMA:
                product, route = widened, taken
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
        if product.lhs != lhs.dtype:
            why = (
                f"every value of {lhs.dtype} is a value of {product.lhs}, which the unit multiplies, so the operands "
                "convert as they are staged and the product is the same"
            )
            name = f"type of the dot at line {line}"
            self.decisions.append(Decision("matrix", name, why, op.span, value=str(product.lhs)))
        if route.shape is not None:
            unit = "x".join(map(str, (*self.facts.shape[:2], self.facts.depth_of(product) or "")))
            why = f"{m}x{n} over k={k} against the unit's {unit} block"
            self.decisions.append(
                Decision("matrix", f"size class of the dot at line {line}", why, op.span, value=route.shape.value)
            )
        form = self.facts.scaled_form(product)
        instruction = self.facts.instruction(product.lhs, product.rhs) if form is None else form.text
        if route.kind is RouteKind.MMA and instruction:
            depth = self.facts.depth_of(product)
            runs = "" if form is None else f", a scale of {product.scale} for each run of {form.run} of k"
            why = f"{instruction}: the unit multiplies {product.lhs} by {product.rhs}{runs}, {depth} of k, into float32"
            name = f"instruction of the dot at line {line}"
            self.decisions.append(Decision("matrix", name, why, op.span, value=instruction))
        if route.kind is RouteKind.MMA and self.facts.direct_global:
            reads = "device" if self._direct_parts(op, product) is not None else "stage"
            why = (
                "both operands are whole unit-stride tiles of device memory when they stand inside their tensors, "
                "and the unit loads them there; any other tile is staged"
                if reads == "device"
                else "an operand is not a plain tile of device memory, so the product reads its stages"
            )
            self.decisions.append(Decision("matrix", f"operands of the dot at line {line}", why, op.span, value=reads))
        self._plans[id(op)] = product, route
        return product, route

    def _unit_type(self, product: Product) -> Dtype | None:
        """The type the matrix unit multiplies that holds every value of the product's operands, when both are one
        float type and the accumulator is float32: a conversion to it changes no value, so the unit computes the same
        product. None where no such type exists."""
        if product.lhs != product.rhs or product.acc != F32:
            return None
        return next((unit for unit in (F16, BF16, F32) if unit in self.facts.dtypes and unit.holds(product.lhs)), None)

    def _as_tile(self, op: Dot, kind: RouteKind) -> bool:
        """Whether the result of `op` on the route `kind` is read as a tile, and not stored straight into a tensor."""
        return id(op) not in self._leaves.get(kind, ())

    def _fits(self, product: Product, kind: RouteKind, tile: bool) -> bool:
        return self._spent + self._need(product, kind, tile)[0] <= self.facts.shared_bytes

    def _need(self, product: Product, kind: RouteKind, tile: bool) -> tuple[int, list[_StageKey]]:
        """The new block-shared bytes a product takes, and its stages among them: the operand stages the earlier dots
        do not share, and a product tile of float32 where it runs on the unit and its result is read as a tile."""
        weights = (product.k, product.n) if product.scale is None else (product.n, product.k)
        keys = [
            ("lhs", product.lhs, stage_layout(product.m, product.k, product.lhs)[1]),
            ("rhs", product.rhs, stage_layout(*weights, product.rhs)[1]),
        ]
        if (scale := product.scale) is not None:
            keys += [
                ("lhs scales", scale, stage_layout(product.m, product.runs, scale)[1]),
                ("rhs scales", scale, stage_layout(product.n, product.runs, scale)[1]),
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

    def _stage(
        self, product: Product, lhs: Value, rhs: Value, across: tuple[TileLoad, MakeView] | None = None
    ) -> tuple[_Stage, _Stage]:
        """Stores both operand tiles in their stages between two barriers.

        The first barrier frees the stages from the previous product that read them, the second orders the stores
        before any read. `across` is the right operand's load and view where its stage holds it transposed
        (`_across`)."""
        self.builder.barrier(BarrierScope.BLOCK)
        left = self._stage_one(product, 0, lhs)
        right = self._stage_one(product, 1, rhs) if across is None else self._stage_across(product, *across)
        self.builder.barrier(BarrierScope.BLOCK)
        return left, right

    def _across(self, operand: Value) -> tuple[TileLoad, MakeView] | None:
        """The load and view of a right operand whose stage holds it transposed, or None.

        It is a whole tile of a launch matrix that steps one element along its first axis, as the transpose of a
        row-major matrix does (`x @ w.T`). Stored as the product reads it, each lane would move elements a row of
        memory apart, one a load; stored as memory holds it, lanes move runs of consecutive elements, and the unit
        reads the stage's blocks transposed. None for any other operand, and on a unit that loads no block
        transposed."""
        load = self._defs.get(operand)
        made = self._defs.get(load.view) if isinstance(load, TileLoad) else None
        if not (isinstance(load, TileLoad) and isinstance(made, MakeView)) or any(load.squeezed):
            return None
        held = self.facts.unit is MatrixUnit.SIMDGROUP_8X8 and (made.ptr, *made.strides) in self.facts.first_unit
        return (load, made) if held else None

    def _stage_across(self, product: Product, load: TileLoad, made: MakeView) -> _Stage:
        """Stores the right operand's tile in its stage as n rows of k.

        The tile is read through the tensor's view with its axes exchanged, whose rows are runs of consecutive
        elements."""
        b = self.builder
        view = b.make_view(
            self.lookup(made.ptr),
            [self.lookup(extent) for extent in reversed(made.extents)],
            [self.lookup(stride) for stride in reversed(made.strides)],
            self.lookup(made.offset),
        )
        tile = b.tile_load(
            view,
            [self.lookup(start) for start in reversed(load.starts)],
            tuple(reversed(load.extents)),
            tuple(reversed(load.squeezed)),
            [None if bound is None else self.lookup(bound) for bound in reversed(load.bounds)],
        )
        return replace(self._stage_tile("rhs", tile, product.rhs, product.n, product.k), crossed=True)

    def _stage_one(self, product: Product, side: int, tile: Value) -> _Stage:
        """Stores the operand tile of one side of a product (0 the left) in its stage, converted to the type the
        product computes in where it is stored in another."""
        role, dtype, rows, cols = (
            ("lhs", product.lhs, product.m, product.k) if side == 0 else ("rhs", product.rhs, product.k, product.n)
        )
        return self._stage_tile(role, tile, dtype, rows, cols)

    def _stage_tile(self, role: str, tile: Value, dtype: Dtype, rows: int, cols: int) -> _Stage:
        """Stores the `rows` by `cols` tile in the stage `role` of `dtype`, converted to it where it is held in
        another."""
        b = self.builder
        if isinstance(held := tile.type, TileType) and held.dtype != dtype:
            tile = b.cast(tile, replace(held, dtype=dtype))
        stride, count = stage_layout(rows, cols, dtype)
        pointer = self._shared((role, dtype, count), dtype, count)
        view = b.make_view(pointer, (self._c(rows), self._c(cols)), (self._c(stride), self._c(1)), self._c(0))
        zero = self._c(0)
        attrs = (("zero_invalid", True),)
        b.emit(TileStore(view, (zero, zero), (rows, cols), (False, False), (None, None), tile, attrs=attrs))
        return _Stage(pointer, stride)

    def _unringed(self, op: For, why: str) -> None:
        """Record that the loop `op` takes no ring, and why."""
        self.decisions.append(Decision("matrix", "stages of the k loop", why, op.span, value="none"))

    def _scaling_of(self, op: Dot) -> _Scaling | None:
        """The operands of `op` where both are block-scaled tiles, the right one transposed, else None; one scaled
        operand beside a plain one is a refusal by name."""
        left, right = self._defs.get(op.lhs), self._defs.get(op.rhs)
        weights = self._defs.get(right.x) if isinstance(right, Transpose) else None
        if isinstance(left, Scaled) and isinstance(weights, Scaled):
            ours, theirs = _matrix(left.scales, op), _matrix(weights.scales, op)
            if (ours.dtype, ours.shape[1]) != (theirs.dtype, theirs.shape[1]):
                raise TargetError(
                    "a block-scaled product",
                    self.facts.arch,
                    f"the left operand has {ours.shape[1]} scales of {ours.dtype} a row and the right "
                    f"{theirs.shape[1]} of {theirs.dtype}, and one instruction scales both over the same runs of k",
                    "give both operands scales of one type, one for each run of the same length",
                    span=op.span,
                )
            return _Scaling(left.codes, left.scales, weights.codes, weights.scales)
        if isinstance(left, Scaled) or isinstance(weights, Scaled) or isinstance(right, Scaled):
            raise TargetError(
                "a block-scaled product",
                self.facts.arch,
                "one operand carries scales, and the other is not the transposed weights that carry them too",
                "write `a.scaled(sa) @ w.scaled(sw).transpose()`, or dequantize both operands",
                span=op.span,
            )
        return None

    def _admit_scaled(self, op: Dot, product: Product, route: Route) -> None:
        """Refuses by name a block-scaled product the target's matrix unit does not multiply as it stands: a pair of
        types it has no scaled instruction for, scales of a type or over runs of k that none of its instructions takes,
        or a shape it does not tile."""
        arch = self.facts.arch
        if not (forms := self.facts.scalings(product.lhs, product.rhs)):
            raise TargetError(
                "a block-scaled product",
                arch,
                f"the matrix unit of {arch} has no block-scaled instruction for {product.lhs} by {product.rhs}",
                f"{self._scaled_elsewhere(product)}dequantize the operands and multiply plain tiles",
                span=op.span,
            )
        if (form := self.facts.scaled_form(product)) is None:
            takes = " or ".join(f"one {NAMES[each.scale]} for each {each.run} of k" for each in forms)
            raise TargetError(
                "a block-scaled product",
                arch,
                f"the unit scales {product.lhs} by {product.rhs} with {takes}, and these {product.runs} scales of "
                f"{product.scale} cover {product.k / product.runs:g} of k each",
                f"give {takes}",
                span=op.span,
            )
        if route.kind is not RouteKind.MMA:
            raise TargetError(
                "a block-scaled product",
                arch,
                f"it takes no matrix unit here: {route.why}",
                f"use whole blocks of the unit (16 by 8, and {form.depth} of k) and the routine reduction order",
                span=op.span,
            )

    @staticmethod
    def _scaled_elsewhere(product: Product) -> str:
        """Where else a block-scaled product runs, as the opening of what to do instead: the instructions that take
        its scales and the cards that have each, or, where no unit takes them, the scales the units that multiply its
        pair of types take. Empty where no unit scales the pair."""
        pair = Token(str(product.lhs)), Token(str(product.rhs))
        cards: dict[ScaledMatrix, list[str]] = {}
        for card in all_targets():
            for form in card.matrix_scalings(*pair) if (*pair, Token.F32) in card.tensor_core else ():
                cards.setdefault(form, []).append(card.arch)
        if not cards:
            return ""
        assert product.scale is not None, "a block-scaled product has scales"
        wanted = (FORMATS.get(product.scale), product.k // product.runs)
        if taking := [form for form in cards if (form.scale, form.run) == wanted]:
            named = " or ".join(f"`{form.text}` ({', '.join(cards[form])})" for form in taking)
            return f"run it on a card with {named}, or "
        takes = " or ".join(sorted({f"one {NAMES[form.scale]} for each {form.run} of k" for form in cards}))
        archs = ", ".join(sorted({arch for found in cards.values() for arch in found}))
        return f"give {takes} on a card whose unit scales the pair ({archs}), or "

    def _stage_scaled(self, product: Product, parts: _Scaling) -> tuple[_Source, ...]:
        """Stores the codes of both operands, the weights as the (n, k) tile they are, and their scales in stages
        between two barriers, and returns where each is read: the left codes, the weights, the left scales and the
        right scales."""
        b, scale = self.builder, product.scale
        assert scale is not None, "a block-scaled product has a scale type"
        b.barrier(BarrierScope.BLOCK)
        shapes = (
            ("lhs", parts.a_codes, product.lhs, product.m, product.k),
            ("rhs", parts.w_codes, product.rhs, product.n, product.k),
            ("lhs scales", parts.a_scales, scale, product.m, product.runs),
            ("rhs scales", parts.w_scales, scale, product.n, product.runs),
        )
        stages = [
            self._stage_tile(role, self.lookup(tile), dtype, rows, cols) for role, tile, dtype, rows, cols in shapes
        ]
        b.barrier(BarrierScope.BLOCK)
        zero = self._c(0)
        return tuple(_Source(stage.ptr, self._c(stage.stride), zero, INDEX) for stage in stages)

    def _scaled_products(self, op: Dot, product: Product, held: _Held) -> tuple[Value, ...]:
        """The k loop of one group of a block-scaled product: each step loads, once, the blocks of the codes its
        fragments read, the weights' blocks, and the scales of the runs of k its instruction covers (one, two or
        four), and multiplies them into the fragments, which the loop carries. The weights stand as (n, k), so each
        block loads straight, as the left operand's does."""
        b, (um, un, _) = self.builder, self.facts.shape
        grid, origin = held.grid, held.origin
        form = self.facts.scaled_form(product)
        assert form is not None, "an admitted block-scaled product has an instruction"
        depth = form.depth
        lhs, weights, lhs_scales, rhs_scales = self._stage_scaled(product, self._scaled[id(op)])
        rows = [origin.row if i == 0 else b.add(origin.row, self._c(i * um)) for i in range(grid.tile_rows)]
        cols = [origin.col if j == 0 else b.add(origin.col, self._c(j * un)) for j in range(grid.tile_cols)]
        a_base = [b.mul(row, lhs.stride) for row in rows]
        w_base = [b.mul(col, weights.stride) for col in cols]
        sa_base = [b.mul(row, lhs_scales.stride) for row in rows]
        sb_base = [b.mul(col, rhs_scales.stride) for col in cols]
        with b.for_(
            Level.SERIAL, self._c(0), self._c(product.k), self._depth(product), inits=held.frags, name="k"
        ) as loop:
            run = b.div(loop.index, self._c(form.run))
            a_blocks = [
                b.frag_load(lhs.ptr, b.add(base, loop.index), lhs.stride, FragRole.A, um, depth) for base in a_base
            ]
            w_blocks = [
                b.frag_load(weights.ptr, b.add(base, loop.index), weights.stride, FragRole.BT, depth, un)
                for base in w_base
            ]
            sa = [
                b.frag_load(lhs_scales.ptr, b.add(base, run), lhs_scales.stride, FragRole.SA, um, form.scales)
                for base in sa_base
            ]
            sb = [
                b.frag_load(rhs_scales.ptr, b.add(base, run), rhs_scales.stride, FragRole.SB, form.scales, un)
                for base in sb_base
            ]
            loop.yield_(
                *(
                    b.mma(a_blocks[i], w_blocks[j], loop.carried[i * grid.tile_cols + j], sa[i], sb[j])
                    for i in range(grid.tile_rows)
                    for j in range(grid.tile_cols)
                )
            )
        return loop.results

    def _ring(self, op: For, dots: Sequence[Dot]) -> _Ring | None:
        """The ring a staged loop of the products `dots` asks for, or None, with the reason recorded, where the loop
        takes none: more than one product, operands that are not made of whole tiles of device memory placed by plain
        arithmetic of the counter, or stages that do not fit the block's shared memory. A target with no asynchronous
        copy takes the ring of registers."""
        attrs = dict(op.attrs)
        asked, step = int(attrs.get("stages", 0)), self._constants.get(op.step)
        if asked < 2:
            if attrs.get("pipelined"):
                self.decisions.append(
                    Decision("matrix", "stages of the k loop", "each step loads its operands", op.span, value="1")
                )
            return None
        if any(id(dot) in self._scaled for dot in dots):
            return self._unringed(op, "a block-scaled product stages its codes and its scales as each step comes")
        if len(dots) != 1 or not isinstance(step, int):
            return self._unringed(op, "a ring serves a loop of one product and a constant step")
        if (parts := self._operands(op, dots[0])) is None:
            return self._unringed(
                op, "an operand is not made of whole two-axis tiles of device memory, placed by the counter"
            )
        made, late = parts
        loads = tuple(inner for inner in made if isinstance(inner, TileLoad))
        if not self.facts.async_copy:
            return self._register_ring(op, dots[0], step, made, late, loads)
        tiles = [_matrix(load.results[0], dots[0]) for load in loads]
        stored = [tile.dtype for tile in tiles]
        layouts = [stage_layout(tile.shape[0], tile.shape[1], tile.dtype) for tile in tiles]
        sizes = [count * dtype.storage_bytes for (_, count), dtype in zip(layouts, stored, strict=True)]
        product, operands = self._plan(dots[0])[0], (dots[0].lhs, dots[0].rhs)
        results = [load.results[0] for load in loads]
        left, right = (
            results.index(operand) if operand in results and stored[results.index(operand)] == computed else None
            for operand, computed in zip(operands, (product.lhs, product.rhs), strict=True)
        )
        if (left is None or right is None) and dict(op.attrs).get("fit", False):
            return self._unringed(
                op,
                "an operand converts on the way, and a ring of its stored tiles with a conversion a step measured "
                "slower than staging each step; a written stage count takes the ring",
            )
        replaced = sum(sizes[index] for index in {left, right} if index is not None)
        stages = self._stages_that_fit(op, asked, sum(sizes), replaced)
        if stages < 2:
            return self._unringed(
                op, f"two stages of the operands do not fit the block's {self.facts.shared_bytes} shared bytes"
            )
        self._spent += stages * sum(sizes) - replaced
        why = f"asynchronous copies fill the operand stages {stages - 1} steps ahead of the product, one barrier a step"
        if left is None or right is None:
            why = (
                f"asynchronous copies fill stages of the stored tiles {stages - 1} steps ahead, and each step converts "
                "its own from shared memory"
            )
        self.decisions.append(Decision("matrix", "stages of the k loop", why, op.span, value=str(stages)))
        return _Ring(
            loop=op,
            stages=stages,
            step=step,
            product=product,
            operands=operands,
            direct=(left, right),
            made=made,
            late=late,
            loads=loads,
            slots=tuple(
                _Stage(self._shared(None, dtype, stages * count), stride)
                for (stride, count), dtype in zip(layouts, stored, strict=True)
            ),
            counts=tuple(count for _, count in layouts),
        )

    def _register_ring(
        self, op: For, dot: Dot, step: int, made: tuple[Op, ...], late: tuple[Op, ...], loads: tuple[TileLoad, ...]
    ) -> _Ring | None:
        """The ring of a target with no asynchronous copy: two slots for each operand of the product, in the type it
        computes in, standing for the one stage each operand has without a ring, so the loop needs one more stage of
        each than the plain loop does."""
        product = self._plan(dot)[0]
        layouts = [stage_layout(product.m, product.k, product.lhs), stage_layout(product.k, product.n, product.rhs)]
        sizes = [
            count * dtype.storage_bytes for (_, count), dtype in zip(layouts, (product.lhs, product.rhs), strict=True)
        ]
        # the scratch block of a group, which the accumulators leave through where an edge or a conversion needs it
        scratch = self.facts.groups * self.facts.shape[0] * self.facts.shape[1] * F32.storage_bytes
        if self._spent + sum(sizes) + scratch > self.facts.shared_bytes:
            if not dict(op.attrs).get("fit", False):
                raise TargetError(
                    f"pipelined(..., stages={int(dict(op.attrs).get('stages', 0))})",
                    self.facts.arch,
                    f"two stages of the product's operands need {self._spent + sum(sizes) + scratch} block-shared "
                    f"bytes, and the block has {self.facts.shared_bytes}",
                    "leave stages out, or use smaller tiles",
                    span=op.span,
                )
            return self._unringed(
                op, f"two stages of the operands do not fit the block's {self.facts.shared_bytes} shared bytes"
            )
        self._spent += sum(sizes)
        why = (
            "plain loads fill registers with the next step's operands while the product reads this step's stage, "
            "and one barrier a step orders their stores into the other stage"
        )
        self.decisions.append(Decision("matrix", "stages of the k loop", why, op.span, value="2"))
        return _Ring(
            loop=op,
            stages=2,
            step=step,
            product=product,
            operands=(dot.lhs, dot.rhs),
            direct=(0, 1),
            made=made,
            late=late,
            loads=loads,
            slots=tuple(
                _Stage(self._shared(None, dtype, 2 * count), stride)
                for (stride, count), dtype in zip(layouts, (product.lhs, product.rhs), strict=True)
            ),
            counts=tuple(count for _, count in layouts),
            registers=True,
        )

    def _stages_that_fit(self, op: For, asked: int, one: int, replaced: int) -> int:
        """The most stages up to `asked` whose slots fit the block's shared memory, at `one` bytes a stage less the
        `replaced` bytes of the operand stages the slots stand in for. A count the kernel wrote that does not fit is
        refused by name; a `fit` count (AUTO's) is lowered."""
        stages = asked
        while stages >= 2 and self._spent + stages * one - replaced > self.facts.shared_bytes:
            stages -= 1
        if stages < asked and not dict(op.attrs).get("fit", False):
            raise TargetError(
                f"pipelined(..., stages={asked})",
                self.facts.arch,
                f"{asked} stages of the product's operands need {self._spent + asked * one - replaced} block-shared "
                f"bytes, and the block has {self.facts.shared_bytes}",
                "leave stages out, and the compiler takes the most stages that fit, or use smaller tiles",
                span=op.span,
            )
        return stages

    def _operands(self, op: For, dot: Dot) -> tuple[tuple[Op, ...], tuple[Op, ...]] | None:
        """The operations of the loop's body that make the operands of `dot`, in order, when a step ahead can copy
        its tiles from the counter alone: first the scalar arithmetic and the tile loads, then what converts or
        combines the loaded tiles. None when an operation is anything `_copied_ahead` does not admit."""
        inside = {result: inner for inner in op.body.ops for result in inner.results}
        wanted: set[tuple[Value, ...]] = set()
        todo = [dot.lhs, dot.rhs]
        while todo:
            operand = todo.pop()
            if operand in op.body.args[1:]:
                return None
            if (inner := inside.get(operand)) is None or inner.results in wanted:
                continue
            if not self._copied_ahead(inner):
                return None
            wanted.add(inner.results)
            todo.extend(inner.operands())
        chosen = [inner for inner in op.body.ops if inner.results in wanted]
        if not any(isinstance(inner, TileLoad) for inner in chosen):
            return None
        late = tuple(
            inner
            for inner in chosen
            if not isinstance(inner, TileLoad) and any(isinstance(result.type, TileType) for result in inner.results)
        )
        return tuple(inner for inner in chosen if inner not in late), late

    @staticmethod
    def _copied_ahead(inner: Op) -> bool:
        """Whether a step ahead can make `inner` from its counter: scalar arithmetic, a conversion, or a whole
        two-axis tile load of device memory. Nothing with an effect."""
        if not isinstance(inner, TileLoad):
            return isinstance(inner, Const | Index | Cast | Binary | ViewDim)
        kind = inner.view.type
        whole = len(_tile_extents(inner)) == 2
        return whole and isinstance(kind, ViewType) and kind.space is Space.GLOBAL

    def _slot(self, ring: _Ring, index: int, slot: Value) -> Value:
        """The view of `slot` of the ring's stages of load `index`, or of operand `index` of a ring of registers."""
        b, stage = self.builder, ring.slots[index]
        product = ring.product
        if ring.registers:
            rows, cols = (product.m, product.k) if index == 0 else (product.k, product.n)
        else:
            rows, cols = _tile_extents(ring.loads[index])
        place = b.mul(slot, self._c(ring.counts[index]))
        return b.make_view(stage.ptr, (self._c(rows), self._c(cols)), (self._c(stage.stride), self._c(1)), place)

    def _again(self, made: Sequence[Op], remade: dict[Value, Value]) -> None:
        """Emit the operations `made` once more, reading `remade` in place of the values it names, and add their new
        results to it."""
        for inner in made:
            results = tuple(self.fresh(result) for result in inner.results)
            operands = inner.map_operands(lambda old: remade.get(old, self.lookup(old)))
            self.builder.emit(replace(operands, results=results))
            remade.update(zip(inner.results, results, strict=True))

    def _fill(self, ring: _Ring, counter: Value, slot: Value) -> None:
        """Queue the copies of the tiles of the step at `counter` into `slot`, as one committed group. A step past the
        loop's stop queues none: no step reads its slot."""
        b = self.builder
        zero = self._c(0)
        with self._when(b.binary(Arith.LT, counter, self.lookup(ring.loop.stop))):
            remade = {ring.loop.body.args[0]: counter}
            self._again(ring.made, remade)
            for index, load in enumerate(ring.loads):
                rows, cols = _tile_extents(load)
                view, tile = self._slot(ring, index, slot), remade[load.results[0]]
                attrs = (("zero_invalid", True), ("async", True))
                b.emit(TileStore(view, (zero, zero), (rows, cols), (False, False), (None, None), tile, attrs=attrs))
        b.emit(Intrinsic("nv.cp_async_commit_group", ()))

    def _prime(self, ring: _Ring) -> None:
        """Fill the stages the first step reads: the copies of the first `stages - 1` steps, waited for, or the first
        step's tiles stored into the first slot of a ring of registers, and one barrier."""
        b, start = self.builder, self.lookup(ring.loop.start)
        if ring.registers:
            with self._when(b.binary(Arith.LT, start, self.lookup(ring.loop.stop))):
                self._store_ahead(ring, self._operand_tiles(ring, start), self._c(0))
            b.barrier(BarrierScope.BLOCK)
            return
        for ahead in range(ring.stages - 1):
            counter = b.add(start, b.const(ahead * ring.step, start.type)) if ahead else start
            self._fill(ring, counter, self._c(ahead))
        self._settle(ring, None)

    def _operand_tiles(self, ring: _Ring, counter: Value) -> tuple[Value, Value]:
        """The two operand tiles of the step at `counter`, loaded into registers and made the type the product
        computes in."""
        b, product = self.builder, ring.product
        remade = {ring.loop.body.args[0]: counter}
        self._again(ring.made, remade)
        self._again(ring.late, remade)
        lhs, rhs = (remade[operand] if operand in remade else self.lookup(operand) for operand in ring.operands)
        held, dtypes = (lhs.type, rhs.type), (product.lhs, product.rhs)
        lhs, rhs = (
            b.cast(tile, replace(kind, dtype=dtype)) if isinstance(kind, TileType) and kind.dtype != dtype else tile
            for tile, kind, dtype in zip((lhs, rhs), held, dtypes, strict=True)
        )
        return lhs, rhs

    def _store_ahead(self, ring: _Ring, tiles: tuple[Value, Value], slot: Value) -> None:
        """Store the operand tiles held in registers into `slot` of the ring's stages."""
        b, zero, product = self.builder, self._c(0), ring.product
        for index, (tile, shape) in enumerate(
            zip(tiles, ((product.m, product.k), (product.k, product.n)), strict=True)
        ):
            attrs = (("zero_invalid", True),)
            b.emit(
                TileStore(
                    self._slot(ring, index, slot), (zero, zero), shape, (False, False), (None, None), tile, attrs=attrs
                )
            )

    def _register_step(self, ring: _Ring) -> tuple[tuple[_Source, _Source], _Ahead]:
        """Load the tiles of the loop's next step into registers, and return what the current step reads: its slot of
        each operand. The last step loads its own tiles again, so that no load leaves the tensor."""
        b, counter = self.builder, ring.loop.body.args[0]
        wide = counter.type
        assert isinstance(wide, Dtype), "a loop counts in a scalar"
        step = b.div(b.sub(counter, self.lookup(ring.loop.start)), b.const(ring.step, wide))
        onward = b.add(counter, b.const(ring.step, wide))
        tiles = self._operand_tiles(
            ring, b.select(b.binary(Arith.LT, onward, self.lookup(ring.loop.stop)), onward, counter)
        )
        slot = self._as(b.mod(step, b.const(2, wide)), INDEX)
        sources = tuple(
            _Source(stage.ptr, self._c(stage.stride), b.mul(slot, self._c(count)), INDEX)
            for stage, count in zip(ring.slots, ring.counts, strict=True)
        )
        return (sources[0], sources[1]), _Ahead(tiles, slot)

    def _ring_step(self, ring: _Ring) -> tuple[tuple[_Source, _Source], _Ahead | None]:
        """Queue the step `stages - 1` ahead of the loop's current one, and return what the current step reads: its
        slot for an operand that is a stored tile, and the operand's ordinary stage, filled from the slot, for one
        that is converted first."""
        if ring.registers:
            return self._register_step(ring)
        b, counter = self.builder, ring.loop.body.args[0]
        wide = counter.type
        assert isinstance(wide, Dtype), "a loop counts in a scalar"
        step = b.div(b.sub(counter, self.lookup(ring.loop.start)), b.const(ring.step, wide))
        ahead = b.add(counter, b.const((ring.stages - 1) * ring.step, wide))
        later = b.mod(b.add(step, b.const(ring.stages - 1, wide)), b.const(ring.stages, wide))
        self._fill(ring, ahead, self._as(later, INDEX))
        slot = self._as(b.mod(step, b.const(ring.stages, wide)), INDEX)
        tiles = self._slot_tiles(ring, slot) if None in ring.direct else {}
        sources = []
        for side, (operand, index) in enumerate(zip(ring.operands, ring.direct, strict=True)):
            if index is None:
                stage, place = self._stage_one(ring.product, side, tiles[operand]), self._c(0)
            else:
                stage, place = ring.slots[index], b.mul(slot, self._c(ring.counts[index]))
            sources.append(_Source(stage.ptr, self._c(stage.stride), place, INDEX))
        if tiles:
            b.barrier(BarrierScope.BLOCK)
        return (sources[0], sources[1]), None

    def _slot_tiles(self, ring: _Ring, slot: Value) -> dict[Value, Value]:
        """The tiles a step reads back from `slot` and what the ring's `late` operations make of them, by the values
        of the loop's body they stand for."""
        b, zero = self.builder, self._c(0)
        remade = {
            load.results[0]: b.tile_load(self._slot(ring, index, slot), (zero, zero), _tile_extents(load))
            for index, load in enumerate(ring.loads)
        }
        self._again(ring.late, remade)
        return remade

    def _settle(self, ring: _Ring, ahead: _Ahead | None) -> None:
        """Wait until the copies of the next step have arrived, or store the tiles its registers hold into the next
        step's slot, then order them before its reads and this step's reads before the writes that will overwrite its
        slot: one barrier."""
        if ahead is None:
            self.builder.emit(Intrinsic("nv.cp_async_wait_group", (self._c(ring.stages - 2),)))
        else:
            self._store_ahead(ring, ahead.tiles, self.builder.sub(self._c(1), ahead.slot))
        self.builder.barrier(BarrierScope.BLOCK)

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
            _Source(stages[1].ptr, self._c(stages[1].stride), zero, INDEX, stages[1].crossed),
        )

    def _as(self, value: Value, dtype: Dtype) -> Value:
        """`value` counted in `dtype`."""
        return value if value.type == dtype else self.builder.cast(value, dtype)

    def _multiply(self, op: Dot, product: Product, operands: tuple[Value, Value], held: _Held) -> tuple[Value, ...]:
        """The accumulators after the product of `op`."""
        b = self.builder
        grid, origin, frags = held.grid, held.origin, held.frags
        if id(op) in self._scaled:
            return self._scaled_products(op, product, held)
        if (ring := self._rings.get(id(op))) is not None:
            sources, ahead = self._ring_step(ring)
            if held.kind is RouteKind.REGISTERS:
                updated = self._scalar_products(product, sources, held)
            else:
                updated = self._products(product, sources, grid, origin, frags)
            self._settle(ring, ahead)
            return updated
        if held.kind is RouteKind.REGISTERS:
            stages = self._stage(product, *operands)
            return self._scalar_products(product, self._sources(stages), held)
        if (parts := self._direct_parts(op, product)) is None:
            stages = self._stage(product, *operands, across=self._across(op.rhs))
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

    def _direct_parts(self, op: Dot, product: Product) -> list[tuple[TileLoad, MakeView]] | None:
        """The tile loads and their views that `op`'s operands are, when the unit reads them from device memory: each a
        whole load of a two-axis view in global memory, in the type the product computes in, with starts that are
        never negative. None otherwise."""
        stored = (_matrix(op.lhs, op).dtype, _matrix(op.rhs, op).dtype)
        if not self.facts.direct_global or stored != (product.lhs, product.rhs):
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
        them into the fragments, which the loop carries. A crossed right source holds n rows of k, so a column of the
        tile is a row of the stage and k steps along it."""
        b, (um, un, _) = self.builder, self.facts.shape
        uk = self.facts.depth(product.lhs, product.rhs) or self.facts.shape[2]
        lhs, rhs = sources
        unit = RouteKind.MMA
        rows = [
            origin.row if i == 0 else b.add(origin.row, self._times(unit, "matrix_m", i)) for i in range(grid.tile_rows)
        ]
        cols = [
            origin.col if j == 0 else b.add(origin.col, self._times(unit, "matrix_n", j)) for j in range(grid.tile_cols)
        ]
        a_base = [b.add(lhs.base, b.mul(self._as(row, lhs.dtype), lhs.stride)) for row in rows]
        if rhs.crossed:
            b_base = [b.add(rhs.base, b.mul(self._as(col, rhs.dtype), rhs.stride)) for col in cols]
        else:
            b_base = [b.add(rhs.base, self._as(col, rhs.dtype)) for col in cols]
        with b.for_(Level.SERIAL, self._c(0), self._c(product.k), self._depth(product), inits=frags, name="k") as loop:
            a_blocks = [
                b.frag_load(lhs.ptr, b.add(base, self._as(loop.index, lhs.dtype)), lhs.stride, FragRole.A, um, uk)
                for base in a_base
            ]
            role, step = (FragRole.BT if rhs.crossed else FragRole.B), self._as(loop.index, rhs.dtype)
            b_offset = step if rhs.crossed else b.mul(step, rhs.stride)
            b_blocks = [b.frag_load(rhs.ptr, b.add(b_offset, base), rhs.stride, role, uk, un) for base in b_base]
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
            if int(dict(op.attrs).get("stages", 0)) >= 2 and any(isinstance(inner, Dot) for inner in op.body.ops):
                why = "the product keeps no accumulators with its threads, so it has no operand stage to fill ahead"
                self.decisions.append(Decision("matrix", "stages of the k loop", why, op.span, value="none"))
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
        dots = [dot for chain in chains.values() for dot in chain]
        if (ring := self._ring(op, dots)) is not None:
            self._rings[id(dots[0])] = ring
            self._prime(ring)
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
                if self._converts(cast := self._defs.get(store.value), op.results[j], held.kind):
                    self._folded.add(id(cast))
                    why += f", converted to {element(store.value.type)} as they are stored"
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
        scalars into two axes of a tensor of any rank. Fragments of float32 may first pass through the one cast to
        float16 or bfloat16 that is their only reader: the stores of the fragments convert."""
        readers = self._uses.get(result, [])
        value = result
        if len(readers) == 1 and self._converts(readers[0], result, kind):
            value = readers[0].results[0]
            readers = self._uses.get(value, [])
        if len(readers) != 1 or not isinstance(store := readers[0], TileStore) or store.value is not value:
            return None
        made, tile = self._defs.get(store.view), value.type
        if not (isinstance(made, MakeView) and isinstance(tile, TileType)):
            return None
        plane = len(made.strides) == 2 and not any(store.squeezed)
        if (
            element(store.view.type) != tile.dtype
            or _tile_extents(store) != tile.shape
            or not (plane or kind is RouteKind.REGISTERS)
        ):
            return None
        if kind is RouteKind.MMA and not all(self._nonnegative(start) for start in store.starts):
            return None
        return store

    def _converts(self, reader: Op | None, result: Value, kind: RouteKind) -> bool:
        """Whether `reader` is the cast of the float32 fragments `result` to float16 or bfloat16 that a store of the
        fragments does as it writes them (rounding to nearest even)."""
        converted = reader.results[0].type if isinstance(reader, Cast) else None
        return (
            self.facts.converting_store
            and kind is RouteKind.MMA
            and isinstance(reader, Cast)
            and reader.kind is CastKind.CONVERT
            and isinstance(result.type, TileType)
            and result.type.dtype == F32
            and isinstance(converted, TileType)
            and converted.dtype in (F16, BF16)
        )

    def visit_Cast(self, op: Cast) -> None:
        """A cast the fragments' store does is not emitted."""
        if id(op) not in self._folded:
            self.copy(op)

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
        """The accumulator fragments of `held` stored by `op` straight into their tensor, a block at a time. A tensor of
        another float type than the accumulators' is stored by a fragment store that converts where the target has one
        (NVIDIA's), and otherwise takes each block through the group's scratch block, where each lane
        converts the elements it holds as it stores them: the product tile that a conversion would take through shared
        memory is 16 KB at 64 by 64, which holds a core's blocks to one."""
        b, (um, un, _) = self.builder, self.facts.shape
        made = self._defs[op.view]
        assert isinstance(made, MakeView), "a direct consumer stores into a view"
        target = element(made.ptr.type)
        direct = target == F32 or self.facts.fragment_converts  # whether the fragment store takes this pointer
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
                if inside is None and direct:
                    b.frag_store(frag, ptr, offset, stride0)
                    continue
                if scratch is None:
                    groups = self.facts.groups
                    self._charge(groups * um * un * F32.storage_bytes, op)
                    scratch = self._shared(("scratch", F32, groups * um * un), F32, groups * um * un)
                tensor = ptr, base, stride0, stride1
                if not direct or inside is None:
                    self._edge(frag, (r, c), tensor, limits, scratch, group, wide, target)
                    continue
                with b.if_(inside) as branch:
                    with branch.then():
                        b.frag_store(frag, ptr, offset, stride0)
                    with branch.orelse():
                        self._edge(frag, (r, c), tensor, limits, scratch, group, wide, target)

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
        target: Dtype,
    ) -> None:
        """One block through the scratch block of its group: the unit stores it there, and each lane then stores the
        elements it holds that lie inside the tensor, converted to its type `target`. The group's barriers order the
        scratch block's reuse."""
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
            value = self._as(b.load(scratch, b.add(mine, position)), target)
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


def _tile_extents(op: TileLoad | TileStore) -> tuple[int, ...]:
    return tuple(extent for extent, squeezed in zip(op.extents, op.squeezed, strict=True) if not squeezed)


def _matrix(operand: Value, op: Dot) -> TileType:
    """The tile type of an operand of `op`, which must have two axes."""
    if not isinstance(tile := operand.type, TileType) or len(tile.shape) != 2:
        raise Refusal("tile.dot", f"a product over {operand.type}, and the unit takes tiles of two axes", op.span)
    return tile


def _without_dead_fills(body: Region, kernel: Kernel) -> Region:
    """`body` without the fills, tile loads, scalings and transposes nothing reads: the zero fill of an accumulator that
    now lives in fragments, the loads of an operand the unit reads in place, and the tiles of a block-scaled product
    that the unit read as codes and scales, each removal freeing the operands it read."""
    while (kept := _without_unread(body, kernel)) != body:
        body = kept
    return body


def _without_unread(body: Region, kernel: Kernel) -> Region:
    """`body` without the operations of the kinds `_without_dead_fills` drops that no operation of it reads."""
    read = {v for op in kernel_ops(replace(kernel, body=body)) for v in op.operands()}
    dead = Fill | TileLoad | Scaled | Transpose

    def keep(region: Region) -> Region:
        ops = (op.map_regions(keep) for op in region.ops if not isinstance(op, dead) or read.intersection(op.results))
        return replace(region, ops=tuple(ops))

    return keep(body)


def _is_zero(constant: bool | int | float | str | None) -> bool:
    """Whether a constant is a positive zero, which a fill starts an accumulator from."""
    return isinstance(constant, int | float) and constant == 0 and math.copysign(1.0, constant) > 0
