import itertools
import math
import operator
from collections.abc import Callable, Generator, Sequence, Set
from contextlib import contextmanager
from dataclasses import replace
from enum import StrEnum, auto

from ....compiler.contract import ReductionOrder
from ....compiler.dtypes import BF16, F4E2M1, F16, F32, I32, I64, U8, U32, Dtype, Kind, fp, sint, uint
from ....compiler.ir import Fn
from ....compiler.ir import Op as Arith
from ....compiler.layout import SHARED_ALIGNMENT
from ....compiler.matrix import plane
from ....compiler.narrow import FORMATS, NAMES
from ....constants import TILE_SIDE
from ....errors import TargetError
from ....facts.targets import Dtype as Token
from ....facts.targets import Feature, MatrixUnit, ScaledMatrix, Target, all_targets
from ...constants import (
    PACKED_E2M1,
    PLAIN_DEPTH,
    PLAIN_TEXT,
    TCGEN05_COLUMN_STEP,
    TCGEN05_COLUMNS,
    TCGEN05_ROWS,
    TENSOR_MEMORY_COLUMNS,
)
from ...dataclass import node, value
from ..builder import Builder, Rewriter
from ..context import Context, Pass, Refusal
from ..llvm.tcgen05 import instruction as plain_instruction
from ..llvm.tcgen05 import scaled_instruction
from ..ops import (
    AllocLocal,
    AllocShared,
    BarrierScope,
    Binary,
    Broadcast,
    Cast,
    CastKind,
    Const,
    Dot,
    Fill,
    For,
    FragStore,
    Index,
    IndexKind,
    Intrinsic,
    Load,
    MakeView,
    Op,
    Scaled,
    Select,
    TileLoad,
    TileStore,
    Transpose,
    ViewDim,
    Yield,
)
from ..regions import Decision, Kernel, Region, defs, uses, walk, without_unread
from ..types import BOOL, INDEX, FragRole, FragType, Level, PtrType, Space, TileType, ViewType, element
from ..values import Provenance, Value
from ..verify import divergent_values
from .chunks import pure

REGISTERS = 64
UNIT_TYPES = (F16, BF16, F32)
NARROW_FLOATS = (fp(4, 3), fp(5, 2), fp(3, 2), fp(2, 3), F4E2M1)
TENSOR_PLAIN = (F16, BF16)
TOKENS = {Token(str(dtype)): dtype for dtype in (*UNIT_TYPES, *NARROW_FLOATS)}
TILE_TOKENS = {Token(str(dtype)): dtype for dtype in (F16, BF16, F32, sint(8), I32)}
TENSOR_STEP_BYTES = 32
CORE_ROWS, CORE_BYTES = 8, 16
LANE_SHIFT = 16
TENSOR_MEMORY_STEP = 32
TILE_DEPTH = 16
TILE_TEXT = "matmul2d"
BLOCK_FACTS = ("matrix_m", "matrix_n", "matrix_k")
MATRIX_AXES = 2


class RouteKind(StrEnum):
    """How a product runs: on the matrix unit with its accumulators in the registers of each group of lanes, on the
    unit that multiplies whole tiles where they lie in device memory into such registers, on the unit that reads whole
    tiles of shared memory and accumulates in the block's tensor memory, in scalar accumulators each thread keeps in
    registers, or as a fold of the accumulator tile. All but the last are resident: their accumulators stay where they
    are across a loop."""

    MMA = auto()
    TILES = auto()
    TENSOR_MEMORY = auto()
    REGISTERS = auto()
    FMA = auto()

    @property
    def resident(self) -> bool:
        return self is not RouteKind.FMA

    @property
    def arithmetic(self) -> str:
        """The arithmetic a route runs, which `explain` names and a receipt keeps: the unit's, or fused
        multiply-adds in k order wherever their accumulators are held."""
        return "mma" if self.grouped or self is RouteKind.TENSOR_MEMORY else "fma"

    @property
    def grouped(self) -> bool:
        """Whether a group of lanes holds the accumulators, a block of the unit at a time."""
        return self in (RouteKind.MMA, RouteKind.TILES)


class ProductShape(StrEnum):
    """How a product's shape stands against the matrix unit's block: the size axis of SPEC 11 for a product."""

    THIN = auto()
    RAGGED = auto()
    FEW = auto()
    WHOLE = auto()


@value
class MatrixFacts:
    """The target facts a product reads (the matrix unit, its dtypes, the group width, the threads, the shared bytes and
    the reduction order). Each is a `target` constant of the planned text where an operation reads it. `unit_strides`
    is the one launch fact: the strides that are one element in every launch of the specialization."""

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
    tensor: frozenset[Dtype] = frozenset()
    tiles: frozenset[tuple[Dtype, ...]] = frozenset()
    unit_strides: frozenset[Value] = frozenset()

    @classmethod
    def of(cls, target: Target, *, threads: int, order: ReductionOrder) -> MatrixFacts:
        """The matrix facts of `target`: the dtypes are the floats the unit multiplies in pairs into float32, and each
        pair has the depth of the one instruction that multiplies it, which is its own for the narrow floats."""
        pairs = target.tensor_core
        dtypes = frozenset(d for d in UNIT_TYPES if (Token(str(d)), Token(str(d)), Token.F32) in pairs)
        found = [(TOKENS[a], TOKENS[b]) for a, b, acc in pairs if acc is Token.F32 and a in TOKENS and b in TOKENS]
        narrow = [Token(str(dtype)) for dtype in NARROW_FLOATS]
        return cls(
            unit=target.matrix_unit,
            dtypes=dtypes,
            depths=frozenset((a, b, target.matrix_depth(Token(str(a)), Token(str(b))) or 0) for a, b in found),
            instructions=frozenset(
                (a, b, target.matrix_instruction(Token(str(a)), Token(str(b))) or "") for a, b in found
            ),
            scaled=frozenset(
                (TOKENS[a], TOKENS[b], form) for a in narrow for b in narrow for form in target.matrix_scalings(a, b)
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
            tensor=frozenset(TENSOR_PLAIN if target.has(Feature.TENSOR_MEMORY) else ()),
            tiles=frozenset(tuple(TILE_TOKENS[token] for token in types) for types in target.tensor_ops),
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
        return self.unit is MatrixUnit.SIMDGROUP_8X8 and self.threads == self.group_width

    @property
    def groups(self) -> int:
        """The groups of lanes in a block."""
        return self.threads // self.group_width

    def block(self, kind: RouteKind) -> tuple[int, int, int]:
        """The (rows, columns, depth) one holder keeps as a block: the unit's, or one scalar of a thread.

        A tile has the depth of its product."""
        if kind is RouteKind.TILES:
            return TILE_SIDE, TILE_SIDE, 1
        return self.shape if kind is RouteKind.MMA else (1, 1, 1)

    def holders(self, kind: RouteKind) -> int:
        """How many holders of blocks a block of threads has: its groups of lanes, or its threads."""
        return self.groups if kind.grouped else self.threads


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


def route_of(product: Product, facts: MatrixFacts, *, placed: bool = False) -> Route:
    """The route of a product: the matrix unit, tensor memory or the fma fold, with the reason.

    The matrix unit takes whole blocks of operands of its types that fold into float32 accumulators, whose blocks
    tile the groups of the block evenly, under the routine reduction order. A block-scaled product a `tcgen05.mma`
    multiplies takes the tensor memory route, and so does a product of float16 or bfloat16 whose accumulator is
    `placed` there."""
    fold = RouteKind.FMA
    if facts.unit is MatrixUnit.NONE or not facts.dtypes:
        return Route(fold, "this target has no matrix unit product for this dot, so the fma fold computes it")
    um, un, _ = facts.shape
    p = product
    if facts.order is not ReductionOrder.ROUTINE:
        return Route(fold, f"the reduction order is {facts.order}, and the unit sums in its own order")
    if (route := _tensor_route(p, facts, placed=placed)) is not None:
        return route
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


def _tensor_columns(n: int) -> int:
    """The columns a `tcgen05.mma` computes for a product of `n` columns, in whole steps of 8.

    The spare ones lie over zero rows of the right operand's tile."""
    return -(-n // TCGEN05_COLUMN_STEP) * TCGEN05_COLUMN_STEP


def _tensor_route(p: Product, facts: MatrixFacts, *, placed: bool) -> Route | None:
    """The route of a product whose accumulator belongs in tensor memory, None for any other product.

    That is a block-scaled product a `tcgen05.mma` multiplies, or one whose accumulator the kernel `placed` there,
    which is float16 or bfloat16 by its own type or folds, with the reason."""
    if (form := facts.scaled_form(p)) is not None and form.tensor_memory:
        return _tensor_fit(p, facts, form.depth)
    if not placed:
        return None
    if p.scale is None and p.lhs == p.rhs and p.lhs in facts.tensor:
        return _tensor_fit(p, facts, PLAIN_DEPTH)
    takes = " or ".join(sorted(map(str, facts.tensor)))
    why = f"the operands are {p.lhs} and {p.rhs}, and `tcgen05.mma` takes tiles of {takes} or block-scaled codes"
    return Route(RouteKind.FMA, why)


def _tensor_fit(p: Product, facts: MatrixFacts, depth: int) -> Route:
    """The tensor memory route of a product `tcgen05.mma` multiplies `depth` of k at a time, if it fits.

    It fits when its tile is at most the 128 rows by 256 columns of one multiply, its k is whole multiplies, and the
    block has the four groups of lanes that write the scales of every row and read the rows; else the route is the
    fma fold, with the reason."""
    fold = RouteKind.FMA
    if p.acc != F32:
        return Route(fold, f"the accumulator is {p.acc}, and the unit accumulates in float32")
    if min(p.m, p.n, p.k) < 1 or p.m > TCGEN05_ROWS or p.n > TCGEN05_COLUMNS:
        why = (
            f"the product {p.m}x{p.n} is not within the {TCGEN05_ROWS} rows by {TCGEN05_COLUMNS} columns of one "
            "tcgen05 multiply"
        )
        return Route(fold, why, ProductShape.RAGGED)
    if p.k % depth:
        return Route(fold, f"the product's k={p.k} is not whole multiplies of {depth} of k", ProductShape.RAGGED)
    if facts.threads % facts.group_width or facts.threads < TCGEN05_ROWS:
        why = (
            f"the block has {facts.threads} threads, and tensor memory serves {TCGEN05_ROWS // facts.group_width} "
            f"whole groups of {facts.group_width} lanes, which write the scales and read the rows"
        )
        return Route(fold, why)
    why = (
        f"whole {TCGEN05_ROWS}x{_tensor_columns(p.n)}x{depth} multiplies of {p.lhs} by {p.rhs} tiles of shared "
        "memory into a float32 accumulator in the block's tensor memory"
    )
    return Route(RouteKind.TENSOR_MEMORY, why, ProductShape.WHOLE)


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
    first), with their tiling. An accumulator in tensor memory is the block's: what the loop carries for it is the
    count of the products it has taken since its zeros, `column` is its first column there, and `commits` the barrier
    its multiplies commit to."""

    frags: tuple[Value, ...]
    grid: Grid
    origin: _Origin
    kind: RouteKind = RouteKind.MMA
    column: int = 0
    commits: _Commits | None = None


@node
class _Commits:
    """Where the multiplies of one accumulator in tensor memory commit: the shared barrier, and each thread's own
    count of the commits made to it since the kernel began. The count's parity names the barrier's phase, which runs on
    when a loop zeroes the accumulator again, so the count is kept apart from the products the accumulator holds."""

    bar: Value
    done: Value


@node
class _TensorMemory:
    """The tensor memory of the block: the shared word that keeps its address, and the columns allocated, a constant
    that is known once the whole kernel is lowered."""

    slot: Value
    columns: Value


@node
class _Tile:
    """A shared tile `tcgen05.mma` reads an operand from: `held` rows, of which the operand has `rows`.

    Its `total` elements are those of the product's `steps` multiplies, one after another."""

    ptr: Value
    rows: int
    held: int
    total: int
    steps: int


@node
class _Multiplies:
    """What the `tcgen05.mma` multiplies of one product read.

    They are the shared tiles of both operands, the instruction's descriptor, and for a block-scaled product the
    columns of tensor memory where the scales of each multiply's rows start, the left operand's then the right's,
    with the scales a row has."""

    tiles: tuple[_Tile, _Tile]
    idesc: int
    scales: tuple[tuple[int, int], ...] = ()
    count: int = 0


@node
class _Placement:
    """Where the elements of a tile lie in the tensor it is loaded from or stored into: the pointer, the element the
    axes it names by one index select, and for each axis its start, its stride, the limits an index stays below and
    whether its start is never negative. `rows` and `cols` are the two axes the tile keeps, and `named` holds where
    the indices of the others lie inside. Everything counts in `wide`, the type of the tensor's strides."""

    ptr: Value
    wide: Dtype
    base: Value
    starts: tuple[Value, ...]
    strides: tuple[Value, ...]
    limits: tuple[tuple[Value, ...], ...]
    nonnegative: tuple[bool, ...]
    zero: Value
    one: Value
    rows: int
    cols: int
    named: Value | None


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
    def _unit_strides(kernel: Kernel, context: Context) -> frozenset[Value]:
        """The stride of each launch tensor along the axis it steps one element along."""
        params = {param.name: param for param in kernel.params}
        found = (f"{each.name}_s{each.unit}" for each in context.facts if each.unit is not None)
        return frozenset(params[name] for name in found if name in params)

    def run(self, kernel: Kernel, context: Context) -> Kernel:
        order = kernel.contract.reduction_order if kernel.contract is not None else ReductionOrder.ROUTINE
        facts = MatrixFacts.of(context.target, threads=context.threads, order=order)
        return _Lowering(replace(facts, unit_strides=self._unit_strides(kernel, context))).run(kernel)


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
        self._leaves: dict[RouteKind, set[int]] = {
            RouteKind.MMA: set(),
            RouteKind.TILES: set(),
            RouteKind.TENSOR_MEMORY: set(),
            RouteKind.REGISTERS: set(),
        }
        self._tensor: _TensorMemory | None = None
        self._tensor_commits: list[_Commits] = []
        self._tensor_used = 0
        self._scale_column: dict[int, int] = {}
        self._from_zero: set[int] = set()
        self._in_place: set[tuple[Value, Value]] = set()
        self._placed_dots: set[Value] = set()
        self._counted: set[Value] = set()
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
        self._varying = (
            divergent_values(kernel.body, (), block=True, workspaces=[w.ptr for w in kernel.workspaces])
            if (self.facts.direct_global or self.facts.tiles) and any(isinstance(op, Dot) for op in self._defs.values())
            else frozenset()
        )
        for dot in (op for op in walk(kernel.body) if isinstance(op, Dot)):
            if (scaling := self._scaling_of(dot)) is not None:
                self._scaled[id(dot)] = scaling
        self._counted = {value for op in walk(kernel.body) for value in self._counts(op, kernel.params)}
        for loop in (op for op in walk(kernel.body) if isinstance(op, For)):
            step = self._constants.get(loop.step)
            if isinstance(step, int) and step > 0 and self._nonnegative(loop.start):
                self._counted.add(loop.body.args[0])
        self._from_zero = {id(op) for op in walk(kernel.body) if isinstance(op, Dot) and op.acc in self._zeros}
        self._find_in_place(kernel.body)
        self._place(kernel.body)
        for loop in (op for op in walk(kernel.body) if isinstance(op, For)):
            for j, dots in self._chains(loop, routes=False).items():
                self._from_zero.update(id(dot) for dot in dots)
                for kind, leaving in self._leaves.items():
                    if self._direct_consumer(loop.results[j], kind) is not None:
                        leaving.update(id(dot) for dot in dots)
        lowered = super().run(kernel)
        if not self.decisions:
            self._refuse_placed(kernel.body)
            return kernel
        lowered = replace(lowered, body=self._in_tensor_memory(lowered.body))
        body = Region(lowered.body.args, (*self._fact_ops, *self.hoisted, *lowered.body.ops))
        body = without_unread(body, set(), may_go=_is_replaced)
        self._refuse_placed(body)
        return replace(lowered, body=body, decisions=(*lowered.decisions, *self.decisions))

    def _fact(self, name: str) -> Value:
        """The target fact `name` as a constant of the top of the kernel, whose provenance is the target."""
        if name not in self._fact_values:
            numbers = dict(zip(BLOCK_FACTS, self.facts.shape, strict=True))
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

    def _times(self, kind: RouteKind, axis: int, count: int) -> Value:
        """`count` multiples of the rows (`axis` 0) or the columns (1) of a route's block.

        The value is a target fact of the matrix unit, else a constant."""
        if kind is not RouteKind.MMA:
            return self._c(count * self.facts.block(kind)[axis])
        extent = self._fact(BLOCK_FACTS[axis])
        return extent if count == 1 else self.builder.mul(extent, self._c(count))

    def visit_Binary(self, op: Binary) -> None:
        """A row scaling of accumulators that stay with their holders happens where they lie (`_chains`)."""
        scaled = self._row_scaled(op)
        if scaled is None or (held := self._held.pop(scaled[0], None)) is None:
            return self.copy(op)
        frags = self._scale_rows(op, held, self.lookup(scaled[1]))
        self._held[op.results[0]] = replace(held, frags=frags)

    def _row_scaled(self, op: Binary) -> tuple[Value, Value] | None:
        """The matrix that `op` multiplies by one factor a row, and the column of the factors."""
        if op.op is Arith.MUL:
            for whole, factor in ((op.lhs, op.rhs), (op.rhs, op.lhs)):
                made, kind = self._defs.get(factor), whole.type
                if (
                    isinstance(made, Broadcast)
                    and isinstance(kind, TileType)
                    and made.x.type == replace(kind, shape=(kind.shape[0], 1))
                    and len(kind.shape) == MATRIX_AXES
                ):
                    return whole, made.x
        return None

    def _scale_rows(self, op: Binary, held: _Held, factors: Value) -> tuple[Value, ...]:
        """The accumulators times the factors of their rows, which pass through block-shared memory."""
        b, kind = self.builder, factors.type
        assert isinstance(kind, TileType), "the factors of the rows are a tile"
        count = stage_layout(kind.shape[0], 1, kind.dtype)[1]
        if ("rows", kind.dtype, count) not in self._stages:
            self._charge(count * kind.dtype.storage_bytes, op)
        b.barrier(BarrierScope.BLOCK)
        stage = self._stage_tile("rows", factors, kind.dtype, kind.shape[0], 1)
        b.barrier(BarrierScope.BLOCK)
        first, stride = b.mul(held.origin.row, self._c(stage.stride)), self._c(stage.stride)
        rows = [b.add(first, self._times(held.kind, 0, i * stage.stride)) for i in range(held.grid.tile_rows)]
        starts = (row for row in rows for _ in range(held.grid.tile_cols))
        return tuple(b.frag_scale(f, stage.ptr, start, stride) for f, start in zip(held.frags, starts, strict=True))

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
        placed = op.results[0] in self._placed_dots
        route = route_of(product, self.facts, placed=placed)
        if scaling is not None:
            self._admit_scaled(op, product, route)
        elif (tiles := self._tiles_route(op, product)) is not None:
            route = tiles
        if placed and route.kind is not RouteKind.TENSOR_MEMORY:
            raise TargetError(
                "a product into tensor memory",
                self.facts.arch,
                f"its accumulator is placed in tensor memory, which holds what `tcgen05.mma` computes, and {route.why}",
                "omit space, and the accumulator stays where the matrix unit keeps this product's",
                span=op.span,
            )
        settled = route.kind.arithmetic == "mma" or scaling is not None
        through = None if settled else self._unit_type(product)
        if through is not None:
            widened = replace(product, lhs=through, rhs=through)
            if (taken := route_of(widened, self.facts)).kind is RouteKind.MMA:
                product, route = widened, taken
        if route.kind is RouteKind.FMA and id(op) in self._from_zero:
            registers = registers_of(product, self.facts)
            if registers is not None and self._fits(op, product, RouteKind.REGISTERS):
                route = registers
        if route.kind is RouteKind.MMA and not self._fits(op, product, RouteKind.MMA):
            need = self._spent + self._need(op, product, RouteKind.MMA)[0]
            route = Route(
                RouteKind.FMA,
                f"its stages and product tile need {need} block-shared bytes, and the block has "
                f"{self.facts.shared_bytes}",
            )
        if not self._fits(op, product, route.kind):
            need = self._spent + self._need(op, product, route.kind)[0]
            raise Refusal(
                "tile.dot",
                f"its operand stages need {need} block-shared bytes, and the block has {self.facts.shared_bytes}",
                op.span,
            )
        need, keys = self._need(op, product, route.kind)
        self._spent += need
        self._reserved |= set(keys)
        line = op.span.line if op.span is not None else 0
        what = f"dot ({m}, {n}) at line {line}"
        self.decisions.append(Decision("matrix", what, route.why, op.span, value=route.kind.arithmetic))
        if (product.lhs, product.rhs) != (lhs.dtype, rhs.dtype):
            stored = " and ".join(dict.fromkeys((str(lhs.dtype), str(rhs.dtype))))
            why = (
                f"every value of {stored} is a value of {product.lhs}, which the unit multiplies, so the operands "
                "convert as they are staged and the product is the same"
            )
            name = f"type of the dot at line {line}"
            self.decisions.append(Decision("matrix", name, why, op.span, value=str(product.lhs)))
        form = self.facts.scaled_form(product)
        text, depth = self.facts.instruction(product.lhs, product.rhs), self.facts.depth_of(product)
        if form is not None:
            text = form.text
        elif route.kind is RouteKind.TENSOR_MEMORY:
            text, depth = PLAIN_TEXT, PLAIN_DEPTH
        elif route.kind is RouteKind.TILES:
            text, depth = TILE_TEXT, k
        if route.shape is not None:
            tensor = placed or (form is not None and form.tensor_memory)
            tile = route.kind is RouteKind.TILES
            unit_block = self.facts.block(route.kind if tile else RouteKind.MMA)
            block = (TCGEN05_ROWS, TCGEN05_COLUMNS) if tensor else unit_block[:2]
            unit = "x".join(map(str, (*block, depth or "")))
            why = f"{m}x{n} over k={k} against the unit's {unit} block"
            self.decisions.append(
                Decision("matrix", f"size class of the dot at line {line}", why, op.span, value=route.shape.value)
            )
        if route.kind.arithmetic == "mma" and text:
            runs = "" if form is None else f", a scale of {product.scale} for each run of {form.run} of k"
            why = f"{text}: the unit multiplies {product.lhs} by {product.rhs}{runs}, {depth} of k, into {product.acc}"
            name = f"instruction of the dot at line {line}"
            self.decisions.append(Decision("matrix", name, why, op.span, value=text))
        if route.kind is RouteKind.MMA and self.facts.direct_global:
            reads = "device" if self._direct_parts(op, product) is not None else "stage"
            why = (
                "one group broadcasts the indexed row and reads whole in-bounds unit-stride tiles "
                "from device memory, staging any other tile"
                if reads == "device"
                else "the product has no eligible indexed pair of device tiles"
            )
            self.decisions.append(Decision("matrix", f"operands of the dot at line {line}", why, op.span, value=reads))
        self._plans[id(op)] = product, route
        return product, route

    def _unit_type(self, product: Product) -> Dtype | None:
        """The type the matrix unit multiplies that holds every value of both operands of a product into float32: a
        conversion to it changes no value, so the unit computes the same product. None where no such type exists."""
        if product.acc != F32:
            return None
        units = (unit for unit in (F16, BF16, F32) if unit in self.facts.dtypes)
        return next((unit for unit in units if unit.holds(product.lhs) and unit.holds(product.rhs)), None)

    def _as_tile(self, op: Dot, kind: RouteKind) -> bool:
        """Whether the result of `op` on the route `kind` is read as a tile, and not stored straight into a tensor."""
        return id(op) not in self._leaves.get(kind, ())

    def _fits(self, op: Dot, product: Product, kind: RouteKind) -> bool:
        return self._spent + self._need(op, product, kind)[0] <= self.facts.shared_bytes

    def _need(self, op: Dot, product: Product, kind: RouteKind) -> tuple[int, list[_StageKey]]:
        """The new block-shared bytes a product takes, and its stages among them.

        They are the operand stages that the earlier dots do not share, and a product tile of float32 where it runs on
        the unit and its result is read as a tile."""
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
        if kind is RouteKind.TILES:
            keys = [key for key, axis in zip(keys, self._read_in_place(op), strict=True) if axis is None]
        if kind is RouteKind.TENSOR_MEMORY:
            tiles = (("lhs", TCGEN05_ROWS), ("rhs", product.n))
            keys += [self._tensor_tile_key(role, rows, product) for role, rows in tiles]
        new = [key for key in keys if key not in self._reserved]
        need = sum(count * dtype.storage_bytes for _, dtype, count in new)
        if kind.resident and self._as_tile(op, kind):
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
        held = self.facts.unit is MatrixUnit.SIMDGROUP_8X8 and made.strides[0] in self.facts.unit_strides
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
        if route.kind not in (RouteKind.MMA, RouteKind.TENSOR_MEMORY):
            whole = (
                f"a tile of at most {TCGEN05_ROWS} rows by {TCGEN05_COLUMNS} columns in a block of {TCGEN05_ROWS} "
                f"threads or more, {form.depth} of k a multiply,"
                if form.tensor_memory
                else f"whole blocks of the unit (16 by 8, and {form.depth} of k)"
            )
            raise TargetError(
                "a block-scaled product",
                arch,
                f"it takes no matrix unit here: {route.why}",
                f"use {whole} and the routine reduction order",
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
            for form in card.matrix_scalings(*pair):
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

    def _place(self, body: Region) -> None:
        """Marks the products whose accumulator is a tile placed in tensor memory.

        They are the run of products that starts at the tile's zeros, written in a row or as the chain one loop
        carries. The sums leave tensor memory where that run ends, so a product that adds to the tile anywhere else
        is refused by name, never computed in another place."""
        live = {result for op in walk(body) if _placed(op) for result in op.results}
        left: set[Value] = set()
        for op in walk(body):
            if isinstance(op, For):
                self._place_carried(op, live, left)
            elif isinstance(op, Dot) and op.acc in live:
                self._placed_dots.add(op.results[0])
                live.add(op.results[0])
            elif isinstance(op, Dot) and op.acc in left:
                raise self._outside_the_run(op)

    def _place_carried(self, op: For, live: Set[Value], left: set[Value]) -> None:
        """Marks the chains the loop `op` carries from a placed tile's zeros, and adds to what has `left`.

        A chain's sums leave tensor memory with the loop's result. A `live` tile the loop carries without such a
        chain, or one that has left already, is out of tensor memory inside the loop too."""
        chains = self._chains(op, routes=False)
        for j, init in enumerate(op.inits):
            if init in live and j in chains:
                self._placed_dots.update(dot.results[0] for dot in chains[j])
                left.add(op.results[j])
            elif init in live or init in left:
                left.add(op.body.args[1 + j])

    def _outside_the_run(self, op: Dot) -> TargetError:
        """The refusal of a product that adds to a placed tile after its run of products has ended."""
        return TargetError(
            "a product into tensor memory",
            self.facts.arch,
            "this product adds to a tile placed in tensor memory outside the one run of products that starts at its "
            "zeros, and tensor memory keeps the sums of that run alone: products written in a row, or the one loop "
            "that carries them from the zeros",
            "put every product of the tile in that one loop, or omit space",
            span=op.span,
        )

    def _refuse_placed(self, body: Region) -> None:
        """Refuses by name a tile placed in tensor memory that `body` still reads.

        It is one that no product took for its accumulator, and tensor memory holds nothing else."""
        for op in walk(body):
            if _placed(op):
                raise TargetError(
                    "a tile in tensor memory",
                    self.facts.arch,
                    "this tile is read or written as a plain tile, and tensor memory holds only the accumulator of "
                    "matrix products, which a store or a tile read takes out whole",
                    "accumulate products into it from its zeros with `acc += a @ b`, or omit space",
                    span=op.span,
                )

    def _tensor_memory(self, op: Op) -> _TensorMemory:
        """The block's tensor memory, named by the first accumulator `op` puts there.

        `_in_tensor_memory` allocates and frees it."""
        if self._tensor is None:
            self._charge(SHARED_ALIGNMENT, op)
            self._tensor = _TensorMemory(self._shared(None, U32, 1), self.builder.value(INDEX))
        return self._tensor

    def _take_columns(self, count: int, op: Op) -> int:
        """The first of `count` columns of the block's tensor memory that nothing holds yet.

        A kernel that asks for more columns than a block has is refused by name."""
        first = self._tensor_used
        if first + count > TENSOR_MEMORY_COLUMNS:
            raise TargetError(
                "tensor memory",
                self.facts.arch,
                f"the accumulators and scales of this kernel's products need {first + count} columns, and a block "
                f"allocates at most {TENSOR_MEMORY_COLUMNS}",
                "use narrower tiles, or fewer accumulators at once",
                span=op.span,
            )
        self._tensor_used += count
        return first

    def _in_tensor_memory(self, body: Region) -> Region:
        """`body` between the allocation of the block's tensor memory and its release.

        A kernel whose products took none is returned as it is. The columns are allocated at entry (`_tensor_entry`)
        and freed at the kernel's end (`_tensor_exit`), which every thread reaches: the capture refuses a `return`
        before a kernel's end."""
        if (tensor := self._tensor) is None:
            return body
        columns = max(TENSOR_MEMORY_STEP, 1 << (self._tensor_used - 1).bit_length())
        size = Const(columns, Provenance.literal(), results=(tensor.columns,))
        entry, leave = self._tensor_entry(tensor), self._tensor_exit(tensor)
        why = (
            f"its products hold {self._tensor_used} columns, which the first group of lanes allocates at entry, as "
            f"the power of two of {TENSOR_MEMORY_STEP} or more that tcgen05 takes, and frees at the kernel's end"
        )
        self.decisions.append(Decision("matrix", "tensor memory of the block", why, None, value=f"{columns} columns"))
        return Region(body.args, (size, *entry, *body.ops, *leave))

    def _tensor_entry(self, tensor: _TensorMemory) -> list[Op]:
        """What a kernel does before its first product into tensor memory.

        The first group of lanes allocates the columns into the shared word and gives up the allocation lock, one
        thread initializes each accumulator's barrier, every thread zeroes its counts of their commits, and a block
        barrier orders the shared writes before any use."""
        b = self.builder
        with b.region() as entry:
            thread = b.index(IndexKind.THREAD_RANK)
            with self._when(b.lt(thread, self._c(self.facts.group_width))):
                b.emit(Intrinsic("nv.tcgen05_alloc", (b.ptr_add(tensor.slot, self._c(0)), tensor.columns)))
                b.emit(Intrinsic("nv.tcgen05_relinquish", ()))
            with self._when(b.eq(thread, self._c(0))):
                for commits in self._tensor_commits:
                    b.emit(Intrinsic("nv.mbarrier_init", (b.ptr_add(commits.bar, self._c(0)), b.const(1, U32))))
            for commits in self._tensor_commits:
                b.store(commits.done, self._c(0), b.const(0, U32))
            b.barrier(BarrierScope.BLOCK)
        return entry.ops

    def _tensor_exit(self, tensor: _TensorMemory) -> list[Op]:
        """What a kernel does at its end: the first group of lanes frees the columns behind a block barrier."""
        b = self.builder
        with b.region() as leave:
            b.emit(Intrinsic("nv.tcgen05_fence_before", ()))
            b.barrier(BarrierScope.BLOCK)
            with self._when(b.lt(b.index(IndexKind.THREAD_RANK), self._c(self.facts.group_width))):
                b.emit(Intrinsic("nv.tcgen05_dealloc", (b.load(tensor.slot, self._c(0)), tensor.columns)))
        return leave.ops

    def _tensor_tile_key(self, role: str, rows: int, product: Product) -> _StageKey:
        """The key of the shared tile `tcgen05.mma` reads the operand `role` of a product from.

        The tile holds `rows` in whole core matrices, each row with the 32 bytes of k of each of the product's
        multiplies."""
        held = -(-rows // CORE_ROWS) * CORE_ROWS
        dtype = product.lhs if product.scale is None else U8
        steps = product.k // self._tensor_depth(product)
        return f"{role} tensor tile", dtype, held * (TENSOR_STEP_BYTES // dtype.storage_bytes) * steps

    def _tensor_tile(self, role: str, rows: int, held: int, product: Product) -> _Tile:
        """The shared tile of `held` rows `tcgen05.mma` reads the operand `role` of a product from.

        The operand has `rows` of them, and a later product of the same shape reuses the tile."""
        key = self._tensor_tile_key(role, held, product)
        _, dtype, total = key
        return _Tile(self._shared(key, dtype, total), rows, held, total, product.k // self._tensor_depth(product))

    def _tensor_tiles(self, product: Product) -> tuple[_Tile, _Tile]:
        """The shared tiles `tcgen05.mma` reads the left and the right operand of a product from."""
        return (
            self._tensor_tile("lhs", product.m, TCGEN05_ROWS, product),
            self._tensor_tile("rhs", product.n, _tensor_columns(product.n), product),
        )

    def _tensor_depth(self, product: Product) -> int:
        """The k one `tcgen05.mma` of a product covers: its block-scaled instruction's, or that of `kind::f16`."""
        return PLAIN_DEPTH if (form := self.facts.scaled_form(product)) is None else form.depth

    def _tensor_products(
        self, op: Dot, product: Product, operands: tuple[Value, Value], held: _Held
    ) -> tuple[Value, ...]:
        """One product into an accumulator in tensor memory, as the count of the products it has taken.

        The operands are staged as any product's, and every thread lays them in the shared tiles `tcgen05.mma` reads:
        the codes of a block-scaled product, whose scales the groups of lanes write into tensor memory
        (`_tensor_scaled`), or the float16 or bfloat16 elements of a plain one (`_tensor_plain`). Behind the fences
        and a block barrier, thread 0 issues the multiplies (`_issue`) and commits them to the accumulator's barrier,
        whose phase every thread then waits for. That phase is the parity of the commits the barrier has taken since
        the kernel began, which each thread counts for itself."""
        b, tensor = self.builder, self._tensor_memory(op)
        (count,) = held.frags
        taddr = b.load(tensor.slot, self._c(0))
        scaled = id(op) in self._scaled
        multiplies = self._tensor_scaled(op, product, taddr) if scaled else self._tensor_plain(product, operands)
        self._fence_tiles()
        bar, done = self._count_commit(held)
        with self._when(b.eq(b.index(IndexKind.THREAD_RANK), self._c(0))):
            self._issue(multiplies, taddr, held)
            b.emit(Intrinsic("nv.tcgen05_commit", (bar,)))
        self._await_commit(bar, done)
        return (b.add(count, self._c(1)),)

    def _fence_tiles(self) -> None:
        """Orders every thread's writes of the tiles and the scales before the multiplies that read them."""
        b = self.builder
        b.intrinsic("thread.fence_proxy_async", (), U32)
        b.emit(Intrinsic("nv.tcgen05_fence_before", ()))
        b.barrier(BarrierScope.BLOCK)
        b.emit(Intrinsic("nv.tcgen05_fence_after", ()))

    def _count_commit(self, held: _Held) -> tuple[Value, Value]:
        """The barrier an accumulator's next commit arrives at, and the thread's count of those before it.

        The thread's count moves on by the commit to come, whose phase is the parity of the count returned."""
        b, zero, commits = self.builder, self._c(0), held.commits
        assert commits is not None, "an accumulator in tensor memory has a barrier"
        bar, done = b.ptr_add(commits.bar, zero), b.load(commits.done, zero)
        b.store(commits.done, zero, b.add(done, b.const(1, U32)))
        return bar, done

    def _await_commit(self, bar: Value, done: Value) -> None:
        """Every thread waits for the phase of `bar` that the commit after `done` others completes.

        The tiles are then free for the next product, and the accumulator may be read."""
        b = self.builder
        b.emit(Intrinsic("nv.mbarrier_wait_parity", (bar, b.binary(Arith.AND, done, b.const(1, U32)))))
        b.emit(Intrinsic("nv.tcgen05_fence_after", ()))

    def _issue(self, multiplies: _Multiplies, taddr: Value, held: _Held) -> None:
        """Thread 0's multiplies of one product into its accumulator, one for each step of k its tiles hold.

        A multiply names its tiles by descriptor and, block-scaled, the columns of its rows' scales. The first one
        an accumulator takes since its zeros overwrites it, so nothing zeroes tensor memory."""
        b = self.builder
        (count,) = held.frags
        idesc = b.const(multiplies.idesc, U32)
        accumulator = b.add(taddr, b.const(held.column, U32))
        for step in range(multiplies.tiles[0].steps):
            tiles = [self._descriptor(tile, step) for tile in multiplies.tiles]
            accumulate = b.lt(self._c(0), count) if step == 0 else b.const(True, BOOL)
            if not multiplies.scales:
                b.emit(Intrinsic("nv.tcgen05_mma", (accumulator, *tiles, idesc, accumulate)))
                continue
            scales = [b.add(taddr, b.const(column, U32)) for column in multiplies.scales[step]]
            arguments = (accumulator, *tiles, idesc, *scales, accumulate, self._c(multiplies.count))
            b.emit(Intrinsic("nv.tcgen05_mma_scaled", arguments))

    def _descriptor(self, tile: _Tile, step: int) -> Value:
        """The descriptor of the part of a shared tile that multiply `step` reads.

        The tile is K-major core matrices with no swizzle."""
        b = self.builder
        core, group = self._c(CORE_ROWS * CORE_BYTES), self._c(CORE_ROWS * TENSOR_STEP_BYTES)
        part = b.ptr_add(tile.ptr, self._c(step * (tile.total // tile.steps)))
        return b.intrinsic("nv.tcgen05_descriptor", (part, core, group), uint(64))

    def _tensor_scaled(self, op: Dot, product: Product, taddr: Value) -> _Multiplies:
        """The tiles and scales of a block-scaled product, ready for its multiplies.

        The codes and scales are staged as any block-scaled product's, the codes of both operands laid in their
        tiles (`_lay`), and each row's scales written into the tensor memory at `taddr` (`_lay_scales`), a column of
        words for each 32 rows and multiply."""
        form = self.facts.scaled_form(product)
        assert form is not None and form.tensor_memory, "a block-scaled product in tensor memory has an instruction"
        lhs, weights, lhs_scales, rhs_scales = self._stage_scaled(product, self._scaled[id(op)])
        left, right = self._tensor_tiles(product)
        self._lay(left, lhs, form)
        self._lay(right, weights, form)
        columns = self._scale_columns(op, left, right)
        self._lay_scales(taddr, lhs_scales, form, left, [a for a, _ in columns])
        self._lay_scales(taddr, rhs_scales, form, right, [w for _, w in columns])
        return _Multiplies((left, right), self._scaled_descriptor(product, form), columns, form.scales)

    def _scale_columns(self, op: Dot, left: _Tile, right: _Tile) -> tuple[tuple[int, int], ...]:
        """The columns of tensor memory where each multiply's scales start, the left rows' and the right's.

        A tile's scales take a column of words for each 32 of its rows, and products of one shape share the
        columns."""
        width = self.facts.group_width
        a_columns, every = left.held // width, left.held // width + -(-right.held // width)
        if (key := left.steps * every) not in self._scale_column:
            self._scale_column[key] = self._take_columns(key, op)
        first = self._scale_column[key]
        return tuple((first + step * every, first + step * every + a_columns) for step in range(left.steps))

    @staticmethod
    def _scaled_descriptor(product: Product, form: ScaledMatrix) -> int:
        """The instruction descriptor of a block-scaled product's multiplies, which names e2m1 at 64 of k as packed."""
        left, right = (PACKED_E2M1 if form.code_bits < 8 else str(dtype) for dtype in (product.lhs, product.rhs))
        return scaled_instruction(TCGEN05_ROWS, _tensor_columns(product.n), left, right, str(product.scale))

    def _tensor_plain(self, product: Product, operands: tuple[Value, Value]) -> _Multiplies:
        """The tiles of a float16 or bfloat16 product, ready for its multiplies.

        Both operands are staged as any product's and laid in the tiles `kind::f16` reads (`_lay_plain`), the right
        one's rows being its columns."""
        staged_left, staged_right = self._stage(product, *operands)
        left, right = self._tensor_tiles(product)
        self._lay_plain(left, staged_left, across=False)
        self._lay_plain(right, staged_right, across=True)
        idesc = plain_instruction(TCGEN05_ROWS, _tensor_columns(product.n), str(product.lhs))
        return _Multiplies((left, right), idesc)

    def _core_place(self, place: Value, held: int, each: int) -> tuple[Value, Value, Value]:
        """Where element `place` of a `tcgen05.mma` tile of `held` rows lies.

        It is given as its row, its core matrix along k and its place in that matrix's row of `each` elements. For
        each multiply the tile holds its rows in groups of 8, each group as the 2 core matrices of 8 rows by 16 bytes
        that make its 32 bytes of k (K-major, no swizzle), which is the layout `_descriptor` names."""
        b = self.builder
        matrices = TENSOR_STEP_BYTES // CORE_BYTES
        core, group = CORE_ROWS * each, CORE_ROWS * each * matrices
        step, within = b.div(place, self._c(held * each * matrices)), b.mod(place, self._c(held * each * matrices))
        row = b.add(
            b.mul(b.div(within, self._c(group)), self._c(CORE_ROWS)), b.div(b.mod(within, self._c(core)), self._c(each))
        )
        matrix = b.add(b.mul(step, self._c(matrices)), b.div(b.mod(within, self._c(group)), self._c(core)))
        return row, matrix, b.mod(within, self._c(each))

    @contextmanager
    def _places(self, tile: _Tile, name: str) -> Generator[Value]:
        """Every thread's loop over the elements of a shared tile that its rank reaches, as the place of each."""
        b, threads = self.builder, self.facts.threads
        thread = b.index(IndexKind.THREAD_RANK)
        with b.for_(Level.SERIAL, self._c(0), self._c(-(-tile.total // threads)), name=name) as loop:
            place = b.add(thread, b.mul(loop.index, self._c(threads)))
            with self._when(b.lt(place, self._c(tile.total)) if tile.total % threads else None):
                yield place

    def _lay_plain(self, tile: _Tile, stage: _Stage, *, across: bool) -> None:
        """Lays a staged operand of float16 or bfloat16 in the shared tile `kind::f16` reads.

        A row of a core matrix holds 8 elements (`_core_place`), k ascending, and the rows past the operand's are
        zero. `across` reads the stage of a right operand, whose rows are k and whose columns are the tile's rows."""
        b = self.builder
        dtype = element(tile.ptr.type)
        each = CORE_BYTES // dtype.storage_bytes
        with self._places(tile, "element") as place:
            row, matrix, offset = self._core_place(place, tile.held, each)
            inside = b.lt(row, self._c(tile.rows))
            row, k = b.select(inside, row, self._c(0)), b.add(b.mul(matrix, self._c(each)), offset)
            major, minor = (k, row) if across else (row, k)
            value = b.load(stage.ptr, b.add(b.mul(major, self._c(stage.stride)), minor))
            b.store(tile.ptr, place, b.select(inside, value, b.const(0.0, dtype)))

    def _lay(self, tile: _Tile, source: _Source, form: ScaledMatrix) -> None:
        """Lays the codes of a staged operand in the shared tile `tcgen05.mma` reads.

        A row's 16 bytes of a core matrix (`_core_place`) hold its codes packed from the lowest bit, each at its
        type's own width and k ascending: 16 codes under `kind::mxf8f6f4`, which are the 16 bytes of an 8-bit type, 12
        bytes of 6-bit codes or 8 bytes of 4-bit ones with the rest zero, and 32 e2m1 codes under the `mxf4` kinds.
        Thor read every place of each type so (2026-12-21); a narrow code a byte, the
        container `mma.sync kind::f8f6f4` takes, is read wrong. Rows past the operand's are zero."""
        b = self.builder
        bits = element(source.ptr.type).bits
        codes, mask = CORE_BYTES * 8 // form.code_bits, b.const((1 << bits) - 1, U32)
        with self._places(tile, "byte") as place:
            row, matrix, byte = self._core_place(place, tile.held, CORE_BYTES)
            start = b.mul(byte, self._c(8))
            holds = b.binary(Arith.LAND, b.lt(row, self._c(tile.rows)), b.lt(start, self._c(codes * bits)))
            first = b.add(
                b.mul(b.select(holds, row, self._c(0)), source.stride),
                b.add(b.mul(matrix, self._c(codes)), b.select(holds, b.div(start, self._c(bits)), self._c(0))),
            )
            word = self._code(source, first, mask)
            if bits < 8:
                skip = b.cast(b.mod(start, self._c(bits)), U32)
                after = self._code(source, b.add(first, self._c(1)), mask)
                rest = b.binary(Arith.SHL, after, b.sub(b.const(bits, U32), skip))
                word = b.binary(Arith.OR, b.binary(Arith.SHR, word, skip), rest)
            b.store(tile.ptr, place, b.cast(b.select(holds, word, b.const(0, U32)), U8))

    def _code(self, source: _Source, index: Value, mask: Value) -> Value:
        """The code at `index` of a staged operand, as the low bits of a word under `mask`."""
        b = self.builder
        held = b.cast(b.load(source.ptr, index), uint(element(source.ptr.type).held_bits), CastKind.BITCAST)
        return b.binary(Arith.AND, b.cast(held, U32, CastKind.CONVERT), mask)

    def _lay_scales(
        self, taddr: Value, source: _Source, form: ScaledMatrix, tile: _Tile, firsts: Sequence[int]
    ) -> None:
        """Writes the scales of the rows of a staged operand into tensor memory, for each multiply from its column.

        Row r is lane r % 32 of column r // 32 from the multiply's column of `firsts`. Each of the four groups of
        lanes that tensor memory serves writes the columns of the rows of `tile` in its own lanes, the rows past the
        operand's as zero."""
        b, width = self.builder, self.facts.group_width
        thread = b.index(IndexKind.THREAD_RANK)
        with self._when(b.lt(thread, self._c(TCGEN05_ROWS))):
            lane, lanes = b.mod(thread, self._c(width)), self._lanes(taddr)
            for (step, first), column in itertools.product(enumerate(firsts), range(-(-tile.held // width))):
                if column * width < tile.rows:
                    row = b.add(lane, self._c(column * width))
                    inside = b.lt(row, self._c(tile.rows)) if (column + 1) * width > tile.rows else None
                    word = self._scale_word(source, form.scales, step, row, inside)
                else:
                    word = b.const(0, U32)
                b.emit(Intrinsic("nv.tcgen05_store", (b.add(lanes, b.const(first + column, U32)), word)))

    def _scale_word(self, source: _Source, scales: int, step: int, row: Value, inside: Value | None) -> Value:
        """The word of one row's scales for multiply `step`: its `scales` bytes, the lowest run of k first.

        `inside` is where the row is one of the operand's, None where every lane's is: a row past them reads row 0
        and gives zero. The unit takes a scale without a sign, so the sign bit of a signed type is cleared, as the
        block-scaled `mma.sync` reads it."""
        b = self.builder
        scale = element(source.ptr.type)
        base = b.mul(row if inside is None else b.select(inside, row, self._c(0)), source.stride)
        word = b.const(0, U32)
        for run in range(scales):
            held = b.load(source.ptr, b.add(base, self._c(step * scales + run)))
            byte = b.cast(b.cast(held, uint(scale.held_bits), CastKind.BITCAST), U32, CastKind.CONVERT)
            if scale.signed:
                byte = b.binary(Arith.AND, byte, b.const(0x7F, U32))
            word = b.binary(Arith.OR, word, b.binary(Arith.SHL, byte, b.const(8 * run, U32)))
        return word if inside is None else b.select(inside, word, b.const(0, U32))

    @contextmanager
    def _tensor_row(self, held: _Held, m: int, n: int) -> Generator[tuple[Value, Value, Value]]:
        """A thread's loop over the `n` columns of its row of an `m` by `n` accumulator in tensor memory.

        It gives the row, the column and the value there. Thread t of the block reads row t, 32 lanes a group, and
        every lane of a group that holds a row runs the loop, since the group reads tensor memory together. An
        accumulator no product has written reads as zero, which its columns do not hold."""
        b, width, tensor = self.builder, self.facts.group_width, self._tensor
        assert tensor is not None, "an accumulator in tensor memory named the block's"
        (count,) = held.frags
        thread = b.index(IndexKind.THREAD_RANK)
        with self._when(b.lt(thread, self._c(-(-m // width) * width))):
            lanes = self._lanes(b.load(tensor.slot, self._c(0)))
            first = b.add(lanes, b.const(held.column, U32))
            written, zero = b.lt(self._c(0), count), b.const(0.0, F32)
            with b.for_(Level.SERIAL, self._c(0), self._c(n), name="column") as loop:
                value = b.intrinsic("nv.tcgen05_load", (b.add(first, b.cast(loop.index, U32)),), F32)
                yield thread, loop.index, b.select(written, value, zero)

    def _lanes(self, taddr: Value) -> Value:
        """The address in the tensor memory at `taddr` of the lanes a thread's group reads and writes.

        Group g of the block has the lanes from 32 g."""
        b, width = self.builder, self.facts.group_width
        lane = b.mul(b.div(b.index(IndexKind.THREAD_RANK), self._c(width)), self._c(width))
        return b.add(taddr, b.cast(b.binary(Arith.SHL, lane, self._c(LANE_SHIFT)), U32))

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
        if any(self._plan(dot)[1].kind is RouteKind.TILES for dot in dots):
            return self._unringed(op, "the unit multiplies whole tiles, so a step stages only what no tensor holds")
        if any(id(dot) in self._scaled for dot in dots):
            return self._unringed(op, "a block-scaled product stages its codes and its scales as each step comes")
        if any(dot.results[0] in self._placed_dots for dot in dots):
            return self._unringed(op, "a product into tensor memory lays its tiles as each step comes")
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

    def _loop_step(self, ring: _Ring) -> tuple[Value, Dtype, Value]:
        """The counter of the ring's loop, its type, and which step of the loop it stands at."""
        b, counter = self.builder, ring.loop.body.args[0]
        wide = counter.type
        assert isinstance(wide, Dtype), "a loop counts in a scalar"
        return counter, wide, b.div(b.sub(counter, self.lookup(ring.loop.start)), b.const(ring.step, wide))

    def _register_step(self, ring: _Ring) -> tuple[tuple[_Source, _Source], _Ahead]:
        """Load the tiles of the loop's next step into registers, and return what the current step reads: its slot of
        each operand. The last step loads its own tiles again, so that no load leaves the tensor."""
        b, (counter, wide, step) = self.builder, self._loop_step(ring)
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
        b, (counter, wide, step) = self.builder, self._loop_step(ring)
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
        group = b.index(IndexKind.GROUP_ID if kind.grouped else IndexKind.THREAD_RANK)
        row = self._c(0)
        if grid.rows > 1:
            row = b.mul(b.div(group, self._c(grid.cols)), self._times(kind, 0, grid.tile_rows))
        col = self._c(0)
        if grid.cols > 1:
            col = b.mul(b.mod(group, self._c(grid.cols)), self._times(kind, 1, grid.tile_cols))
        return _Origin(row, col)

    def _zeros_held(self, product: Product, kind: RouteKind, op: Op) -> _Held:
        """The accumulators of a product from zero.

        They are fragments of the unit, scalars of the accumulator's type, or the columns of the block's tensor
        memory, which no product has written yet."""
        if kind is RouteKind.TENSOR_MEMORY:
            zero = self._c(0)
            self._tensor_memory(op)
            column = self._take_columns(_tensor_columns(product.n), op)
            self._charge(SHARED_ALIGNMENT, op)
            done = self.builder.value(PtrType(Space.LOCAL, U32))
            self.hoisted.append(AllocLocal(U32, 1, results=(done,)))
            self._tensor_commits.append(_Commits(self._shared(None, uint(64), 1), done))
            grid = Grid(rows=1, cols=1, tile_rows=1, tile_cols=1)
            return _Held((zero,), grid, _Origin(zero, zero), kind, column, self._tensor_commits[-1])
        grid = grid_of(product, self.facts, kind)
        assert grid is not None, "a resident product has a grid"
        um, un, _ = self.facts.block(kind)
        b = self.builder
        zeros = tuple(
            b.frag_zero(FragRole.C, um, un, product.acc) if kind.grouped else b.const(0.0, product.acc)
            for _ in range(grid.per_group)
        )
        return _Held(zeros, grid, self._origin(grid, kind), kind)

    def _held_type(self, product: Product, kind: RouteKind) -> FragType | Dtype:
        """The type of one accumulator a loop carries, which for tensor memory is the count of its products."""
        if kind is RouteKind.TENSOR_MEMORY:
            return INDEX
        um, un, _ = self.facts.block(kind)
        return FragType(FragRole.C, um, un, product.acc) if kind.grouped else product.acc

    def _sources(self, stages: tuple[_Stage, _Stage]) -> tuple[_Source, _Source]:
        """The stages as the sources a product reads."""
        zero = self._c(0)
        return (
            _Source(stages[0].ptr, self._c(stages[0].stride), zero, INDEX),
            _Source(stages[1].ptr, self._c(stages[1].stride), zero, INDEX, stages[1].crossed),
        )

    def _as(self, value: Value, wanted: Dtype | TileType) -> Value:
        """`value` in the type `wanted`."""
        return value if value.type == wanted else self.builder.cast(value, wanted)

    def _multiply(self, op: Dot, product: Product, operands: tuple[Value, Value], held: _Held) -> tuple[Value, ...]:
        """The accumulators after the product of `op`."""
        b = self.builder
        grid, origin, frags = held.grid, held.origin, held.frags
        if held.kind is RouteKind.TENSOR_MEMORY:
            return self._tensor_products(op, product, operands, held)
        if held.kind is RouteKind.TILES:
            return self._tile_products(op, product, operands, held)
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
        for side, (load, made) in enumerate(parts):
            source, inside = self._device_source(load, made, indexed=side == 1)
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

    def _find_in_place(self, body: Region) -> None:
        """Finds the operands that a product's own block loads, with no write to memory in between.

        A unit that reads a tile as it multiplies then reads what the load reads."""
        loaded: frozenset[Value] = frozenset()
        for op in body.ops:
            if isinstance(op, Dot):
                self._in_place.update((op.results[0], operand) for operand in {op.lhs, op.rhs} & loaded)
            loaded = self._loaded_after(op, loaded)
            for inner in op.regions():
                self._find_in_place(inner)

    @staticmethod
    def _loaded_after(op: Op, loaded: frozenset[Value]) -> frozenset[Value]:
        """The tiles loaded so far whose memory still holds them after `op`."""
        if isinstance(op, TileLoad):
            return loaded | {op.results[0]}
        return loaded if pure(op) or isinstance(op, Dot) else frozenset()

    def _tiles_route(self, op: Dot, product: Product) -> Route | None:
        """The route of a product the unit of whole tiles multiplies, or None.

        Its result is whole tiles, which the groups of the block share evenly. The unit reads an operand where it lies
        in device memory, and any other from the stage it is stored in. `route_of` settles every other product."""
        kind, facts = RouteKind.TILES, self.facts
        if (product.lhs, product.rhs, product.acc) not in facts.tiles or facts.order is not ReductionOrder.ROUTINE:
            return None
        whole = not (product.m % TILE_SIDE or product.n % TILE_SIDE or facts.threads % facts.group_width)
        if not whole or product.k < TILE_DEPTH or grid_of(product, facts, kind) is None:
            return None
        if not self._fits(op, product, kind):
            return None
        staged = [name for name, axis in zip(("left", "right"), self._read_in_place(op), strict=True) if axis is None]
        read = f"with the {' and the '.join(staged)} staged" if staged else "where they lie in device memory"
        why = (
            f"whole {TILE_SIDE}x{TILE_SIDE} tiles of {product.lhs} operands over k={product.k}, which the unit "
            f"multiplies {read} into {product.acc} accumulators, in groups"
        )
        return Route(kind, why, ProductShape.WHOLE)

    def _read_in_place(self, op: Dot) -> tuple[int | None, int | None]:
        """The axis of each operand of `op` whose elements are adjacent in the device memory the unit reads.

        None for an operand it reads from a stage."""
        left, right = (
            self._adjacent(operand) if (op.results[0], operand) in self._in_place else None
            for operand in (op.lhs, op.rhs)
        )
        return left, right

    def _adjacent(self, operand: Value) -> int | None:
        """The axis of tile `operand` whose elements are adjacent in device memory, the last where both are.

        None for a tile that is not loaded from a tensor there, whose place differs between the threads of a block or
        may start before its matrix does. Whether that matrix exists is tested where the tile is read."""
        if (found := self._loaded_from(operand)) is None:
            return None
        load, made = found
        if self._varying.intersection((*made.operands(), *load.starts, *(b for b in load.bounds if b is not None))):
            return None
        placed = zip(load.starts, made.strides, load.squeezed, strict=True)
        kept = [(start, stride) for start, stride, squeezed in placed if not squeezed]
        if not all(self._nonnegative(start) for start, _ in kept):
            return None
        steps = [stride in self.facts.unit_strides or self._constants.get(stride) == 1 for _, stride in kept]
        return next((axis for axis in (1, 0) if steps[axis]), None)

    def _loaded_from(self, operand: Value) -> tuple[TileLoad, MakeView] | None:
        """The load that made tile `operand` and the view it reads, where that lies in device memory."""
        load = self._defs.get(operand)
        made = self._defs.get(load.view) if isinstance(load, TileLoad) else None
        if not (isinstance(load, TileLoad) and isinstance(made, MakeView)):
            return None
        kind = load.view.type
        return (load, made) if isinstance(kind, ViewType) and kind.space is Space.GLOBAL else None

    def _tile_products(
        self, op: Dot, product: Product, operands: tuple[Value, Value], held: _Held
    ) -> tuple[Value, ...]:
        """The sums of one group after the product of `op`, each pair of tiles multiplied over the whole k.

        A tile names what exists of it, so the edges of a tensor need no copy and no branch."""
        b, axes = self.builder, self._read_in_place(op)
        if None in axes:
            b.barrier(BarrierScope.BLOCK)
        left, right = (self._tile_place(op, product, side, operands[side], axes[side]) for side in range(2))
        if None in axes:
            b.barrier(BarrierScope.BLOCK)
        depth = b.math(
            Fn.MINIMUM,
            self._as(self._reach(left, left.cols, product.k), INDEX),
            self._as(self._reach(right, right.rows, product.k), INDEX),
        )
        rows = self._tiles(left, FragRole.AT if axes[0] == 0 else FragRole.A, held, product.k, depth)
        cols = self._tiles(right, FragRole.BT if axes[1] == 0 else FragRole.B, held, product.k, depth)
        return tuple(b.mma(*pair, frag) for pair, frag in zip(itertools.product(rows, cols), held.frags, strict=True))

    def _tile_place(self, op: Dot, product: Product, side: int, tile: Value, axis: int | None) -> _Placement:
        """Where one side of a product (0 the left) lies: in its tensor, or in the stage of `tile`.

        `axis` is the one whose elements are adjacent in the tensor, None for a side the unit reads from its stage."""
        load = self._defs[(op.lhs, op.rhs)[side]]
        if axis is not None and isinstance(load, TileLoad):
            return self._placement(load)
        stage, zero, one = self._stage_one(product, side, tile), self._c(0), self._c(1)
        return _Placement(
            ptr=stage.ptr,
            wide=INDEX,
            base=zero,
            starts=(zero, zero),
            strides=(self._c(stage.stride), one),
            limits=((), ()),
            nonnegative=(True, True),
            zero=zero,
            one=one,
            rows=0,
            cols=1,
            named=None,
        )

    def _reach(self, place: _Placement, axis: int, count: int) -> Value:
        """How many of the `count` elements of a tile along `axis` exist, none where its matrix does not."""
        found = self._existing(place, axis, place.starts[axis], count)
        return found if place.named is None else self.builder.select(place.named, found, place.zero)

    def _tiles(self, place: _Placement, role: FragRole, held: _Held, k: int, depth: Value) -> list[Value]:
        """The tiles of an operand that the group of the sums `held` multiplies, `depth` of the `k` existing."""
        b, left, grid = self.builder, role in (FragRole.A, FragRole.AT), held.grid
        origin, count = (held.origin.row, grid.tile_rows) if left else (held.origin.col, grid.tile_cols)
        side, along = (place.rows, place.cols) if left else (place.cols, place.rows)
        adjacent, spread = (side, along) if role in (FragRole.AT, FragRole.B) else (along, side)
        found = []
        for number in range(count):
            first = b.add(place.starts[side], self._as(b.add(origin, self._c(number * TILE_SIDE)), place.wide))
            corner = {side: first, along: place.starts[along]}
            offset = b.add(b.add(place.base, b.mul(corner[spread], place.strides[spread])), corner[adjacent])
            exist = self._as(self._existing(place, side, first, TILE_SIDE), INDEX)
            shape, extents = ((TILE_SIDE, k), (exist, depth)) if left else ((k, TILE_SIDE), (depth, exist))
            found.append(b.frag_load(place.ptr, offset, place.strides[spread], role, *shape, extents))
        return found

    def _direct_parts(self, op: Dot, product: Product) -> list[tuple[TileLoad, MakeView]] | None:
        """Find a pair of unconverted matrix loads with one indirect right-hand row."""
        stored = (_matrix(op.lhs, op).dtype, _matrix(op.rhs, op).dtype)
        if not self.facts.direct_global or stored != (product.lhs, product.rhs):
            return None
        parts = []
        for operand in (op.lhs, op.rhs):
            if (found := self._loaded_from(operand)) is None:
                return None
            load, made = found
            if len(made.strides) != 2 or any(load.squeezed):
                return None
            if made.strides[0].type != I64 or any(v.type != I64 for v in load.starts):
                return None
            if any(v in self._varying for v in (*made.operands(), *load.bounds) if v is not None):
                return None
            parts.append((load, made))
        lhs, rhs = parts[0][0], parts[1][0]
        if any(v in self._varying for v in (*lhs.starts, rhs.starts[1])):
            return None
        return parts if self._indexed_row(rhs.starts[0]) else None

    def _indexed_row(self, row: Value) -> bool:
        """A widened unsigned index times a constant, read at one address across the group."""
        product = self._defs.get(row)
        if not isinstance(product, Binary) or product.op is not Arith.MUL or row.type != I64:
            return False
        stride = self._constants.get(product.rhs)
        cast = self._defs.get(product.lhs)
        if not (isinstance(stride, int) and 0 < stride < 2**31 and isinstance(cast, Cast) and cast.x.type == U32):
            return False
        load = self._defs.get(cast.x)
        return (
            isinstance(load, Load)
            and isinstance(load.ptr.type, PtrType)
            and load.ptr.type.space is Space.GLOBAL
            and load.ptr not in self._varying
            and load.index not in self._varying
        )

    def _broadcast_row(self, row: Value, op: TileLoad) -> Value:
        """Share the row before branching on bounds, even when the index table could alias a write."""
        b = self.builder
        self._charge(SHARED_ALIGNMENT, op)
        slot = self._shared(None, I64, 1)
        zero = self._c(0)
        b.barrier(BarrierScope.BLOCK)
        with self._when(b.eq(b.index(IndexKind.THREAD_RANK), zero)):
            b.store(slot, zero, row)
        b.barrier(BarrierScope.BLOCK)
        return b.load(slot, zero)

    def _device_source(self, load: TileLoad, made: MakeView, *, indexed: bool) -> tuple[_Source, list[Value]]:
        """The source of a tile load read in place, and what must hold for it: the whole tile stands inside the view's
        extents and the load's stops, and the columns are unit stride."""
        b = self.builder
        wide = self.lookup(made.strides[0]).type
        assert isinstance(wide, Dtype), "a tensor's strides are scalars"
        base, row_stride, column_stride = (self._as(self.lookup(v), wide) for v in (made.offset, *made.strides))
        row = self.lookup(load.starts[0])
        first = self._as(self._broadcast_row(row, load) if indexed else row, wide)
        second = self._as(self.lookup(load.starts[1]), wide)
        inside = []
        for axis, start in enumerate((first, second)):
            extent = b.const(load.extents[axis], wide)
            inside.append(b.binary(Arith.LE, b.const(0, wide), start))
            for limit in self._limits(load, made, axis, lambda v: self._as(v, wide)):
                inside.append(b.binary(Arith.LE, extent, limit))
                inside.append(b.binary(Arith.LE, start, b.sub(limit, extent)))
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
        rows = [origin.row if i == 0 else b.add(origin.row, self._times(unit, 0, i)) for i in range(grid.tile_rows)]
        cols = [origin.col if j == 0 else b.add(origin.col, self._times(unit, 1, j)) for j in range(grid.tile_cols)]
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
        m, n, kind, dtype = product.m, product.n, held.kind, product.acc
        stride, count = stage_layout(m, n, dtype)
        if not reserved:
            self._charge(count * dtype.storage_bytes, op)
        pointer = self._shared(None, dtype, count)
        grid, origin = held.grid, held.origin
        if kind is RouteKind.TENSOR_MEMORY:
            with self._tensor_row(held, m, n) as (row, column, value), self._when(b.lt(row, self._c(m))):
                b.store(pointer, b.add(b.mul(row, self._c(stride)), column), value)
        else:
            row_base = b.mul(origin.row, self._c(stride))
            for i in range(grid.tile_rows):
                for j in range(grid.tile_cols):
                    offset = b.add(
                        b.add(row_base, self._times(kind, 0, i * stride)),
                        b.add(origin.col, self._times(kind, 1, j)),
                    )
                    value = held.frags[i * grid.tile_cols + j]
                    if kind.grouped:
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
        zeros = self._zeros_held(product, kind, op)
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
            origins[j] = self._zeros_held(product, route.kind, dots[0])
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
            if held.kind.grouped:
                frame = f"{held.grid.per_group} fragments of {um}x{un} a group"
                why = "every dot takes the matrix unit, and each group keeps its blocks across the k loop"
            elif held.kind is RouteKind.TENSOR_MEMORY:
                frame = f"{_tensor_columns(product.n)} columns of tensor memory"
                why = "every dot is a tcgen05 multiply, whose sums stay in the block's tensor memory across the k loop"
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
        """The dots of each carried accumulator of a serial loop that stays with its holders.

        It starts as a zero fill, is read only by a chain of dots in the loop body, and reaches the yield through the
        chain's last link. Every dot takes one resident route (`routes` False asks the shape of the chains alone,
        before any route is decided). Accumulators of whole tiles may also have their rows scaled on the way."""
        body = op.body
        if op.level is not Level.SERIAL or not body.ops or not isinstance(yield_op := body.ops[-1], Yield):
            return {}
        producers = {r: o for o in body.ops for r in o.results}
        found: dict[int, tuple[Dot, ...]] = {}
        for j, init in enumerate(op.inits):
            links: list[Dot | Binary] = []
            carried = yield_op.values[j]
            while init in self._zeros and (link := self._link(producers.get(carried))) is not None:
                links.append(link[0])
                carried = link[1]
            dots = tuple(link for link in reversed(links) if isinstance(link, Dot))
            if not dots or carried is not body.args[1 + j]:
                continue
            chain = tuple(reversed(links))
            sole = all(
                len(self._uses.get(value, [])) == 1 and self._uses[value][0] is reader
                for value, reader in zip(
                    (carried, *(link.results[0] for link in chain)), (*chain, yield_op), strict=True
                )
            )
            scaled = len(dots) < len(chain)
            if not sole or (scaled and not routes):
                continue
            kinds = {self._plan(dot)[1].kind for dot in dots} if routes else set()
            if not routes or kinds == {RouteKind.TILES} or (len(kinds) == 1 and not scaled and kinds.pop().resident):
                found[j] = dots
        return found

    def _link(self, op: Op | None) -> tuple[Dot | Binary, Value] | None:
        """A link of a chain of accumulators, a dot or a scaling of the rows, and the accumulators it takes."""
        if isinstance(op, Dot):
            return op, op.acc
        scaled = self._row_scaled(op) if isinstance(op, Binary) else None
        return None if scaled is None or not isinstance(op, Binary) else (op, scaled[0])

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
            or not (plane or kind is not RouteKind.MMA)
        ):
            return None
        if kind.grouped and not all(self._nonnegative(start) for start in store.starts):
            return None
        return store

    def _converts(self, reader: Op | None, result: Value, kind: RouteKind) -> bool:
        """Whether `reader` is the cast of the float32 fragments `result` to float16 or bfloat16 that a store of the
        fragments does as it writes them (rounding to nearest even)."""
        converted = reader.results[0].type if isinstance(reader, Cast) else None
        return (
            self.facts.converting_store
            and kind.grouped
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
        leaves = {
            RouteKind.REGISTERS: self._leave_scalars,
            RouteKind.TENSOR_MEMORY: self._leave_tensor,
            RouteKind.TILES: self._leave_tiles,
        }
        leaves.get(held.kind, self._leave)(op, held)

    def _leave_scalars(self, op: TileStore, held: _Held) -> None:
        """The scalars of `held` stored by `op` straight into their tensor, each where it lies inside: the store's two
        kept axes take the thread's rows and columns, and an axis it names by one index takes that index."""
        b, place = self.builder, self._placement(op)
        wide, rows, cols = place.wide, place.rows, place.cols
        row = b.add(place.starts[rows], self._as(held.origin.row, wide))
        col = b.add(place.starts[cols], self._as(held.origin.col, wide))
        with self._when(place.named):
            for i in range(held.grid.tile_rows):
                r = b.add(row, b.const(i, wide)) if i else row
                in_rows = self._inside(place, rows, r)
                along = b.add(place.base, b.mul(r, place.strides[rows]))
                for j in range(held.grid.tile_cols):
                    c = b.add(col, b.const(j, wide)) if j else col
                    in_cols = self._inside(place, cols, c)
                    with self._when(_all(b, [*in_rows, *in_cols])):
                        index = b.add(along, b.mul(c, place.strides[cols]))
                        b.store(place.ptr, index, held.frags[i * held.grid.tile_cols + j])

    def _placement(self, op: TileLoad | TileStore) -> _Placement:
        """Where the elements of the tile that `op` loads or stores lie in its tensor."""
        b = self.builder
        made = self._defs[op.view]
        assert isinstance(made, MakeView), "a tile lies in a view"
        ptr = self.lookup(made.ptr)
        wide = self.lookup(made.strides[0]).type
        assert isinstance(wide, Dtype), "a tensor's strides are scalars"

        def widen(value: Value) -> Value:
            return self._as(value, wide)

        axes = range(len(made.strides))
        rows, cols = (axis for axis in axes if not op.squeezed[axis])
        starts = tuple(widen(self.lookup(op.starts[axis])) for axis in axes)
        strides = tuple(widen(self.lookup(made.strides[axis])) for axis in axes)
        limits = tuple(tuple(self._limits(op, made, axis, widen)) for axis in axes)
        zero, one = b.const(0, wide), b.const(1, wide)
        nonnegative = tuple(self._nonnegative(op.starts[axis]) for axis in axes)
        fixed = [axis for axis in axes if op.squeezed[axis]]
        base = widen(self.lookup(made.offset))
        for axis in fixed:
            base = b.add(base, b.mul(starts[axis], strides[axis]))
        place = _Placement(ptr, wide, base, starts, strides, limits, nonnegative, zero, one, rows, cols, None)
        named = _all(b, [condition for axis in fixed for condition in self._inside(place, axis, starts[axis])])
        return replace(place, named=named)

    def _inside(self, place: _Placement, axis: int, index: Value) -> list[Value]:
        """What keeps `index` inside `axis` of a placement.

        It stays below each limit, and from 0 where the start can be negative."""
        b = self.builder
        below = [b.binary(Arith.LE, b.add(index, place.one), limit) for limit in place.limits[axis]]
        return below if place.nonnegative[axis] else [b.binary(Arith.GE, index, place.zero), *below]

    def _existing(self, place: _Placement, axis: int, index: Value, count: int) -> Value:
        """How many of the `count` elements of `axis` from `index` on lie inside a placement."""
        b, found = self.builder, self.builder.const(count, place.wide)
        for limit in place.limits[axis]:
            found = b.math(Fn.MINIMUM, found, b.sub(limit, index))
        return b.math(Fn.MAXIMUM, found, place.zero) if place.limits[axis] else found

    def _leave_tiles(self, op: TileStore, held: _Held) -> None:
        """The tiles of sums of `held` stored by `op` straight into their tensor, as far as it reaches."""
        b, place, grid = self.builder, self._placement(op), held.grid
        rows, cols = place.rows, place.cols
        with self._when(place.named):
            for index, frag in enumerate(held.frags):
                i, j = divmod(index, grid.tile_cols)
                down = b.add(place.starts[rows], self._as(b.add(held.origin.row, self._c(i * TILE_SIDE)), place.wide))
                over = b.add(place.starts[cols], self._as(b.add(held.origin.col, self._c(j * TILE_SIDE)), place.wide))
                offset = b.add(b.add(place.base, b.mul(down, place.strides[rows])), b.mul(over, place.strides[cols]))
                extents = self._existing(place, rows, down, TILE_SIDE), self._existing(place, cols, over, TILE_SIDE)
                b.emit(FragStore(frag, place.ptr, offset, place.strides[rows], extents, place.strides[cols]))

    def _leave_tensor(self, op: TileStore, held: _Held) -> None:
        """The rows of an accumulator in tensor memory stored by `op` straight into their tensor.

        Each element goes where it lies inside: thread t of the block stores row t, as `_leave_scalars` places a
        thread's scalars."""
        b, place = self.builder, self._placement(op)
        tile = op.value.type
        assert isinstance(tile, TileType), "a direct consumer stores a tile"
        m, n = tile.shape
        wide, rows, cols = place.wide, place.rows, place.cols
        with self._tensor_row(held, m, n) as (row, column, value):
            down = b.add(place.starts[rows], self._as(row, wide))
            over = b.add(place.starts[cols], self._as(column, wide))
            held_row = [b.lt(row, self._c(m)), *([] if place.named is None else [place.named])]
            with self._when(_all(b, [*held_row, *self._inside(place, rows, down), *self._inside(place, cols, over)])):
                index = b.add(b.add(place.base, b.mul(down, place.strides[rows])), b.mul(over, place.strides[cols]))
                b.store(place.ptr, index, value)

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
        direct = target == F32 or self.facts.fragment_converts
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
        loop carries, one fused multiply-add each.

        Where the order is the routine's own and a thread's registers hold its scalars twice (REGISTERS), the loop
        sums this product from zero and the sum joins the scalars after it, as `acc += a @ b` reads: the error of a
        chain of products then grows with their count, not with the count of their terms. L1_058's 3,360 terms were
        2.5e-4 off at the largest and 6.6e-5 so, at the same time on the Radeon and the Battlemage (8 scalars a
        thread). A thread of 64 scalars keeps the one chain (summed apart, the RTX 3090's kernel was 78% slower), and
        so does a pinned or canonical order, whose bits may not follow how the kernel tiles k."""
        b, (lhs, rhs), grid, origin = self.builder, sources, held.grid, held.origin
        apart = self.facts.order is ReductionOrder.ROUTINE and 2 * len(held.frags) <= REGISTERS
        inits = (b.const(0.0, product.acc),) * len(held.frags) if apart else held.frags
        rows = [origin.row if i == 0 else b.add(origin.row, self._c(i)) for i in range(grid.tile_rows)]
        cols = [origin.col if j == 0 else b.add(origin.col, self._c(j)) for j in range(grid.tile_cols)]
        a_base = [b.add(lhs.base, b.mul(self._as(row, lhs.dtype), lhs.stride)) for row in rows]
        b_base = [b.add(rhs.base, self._as(col, rhs.dtype)) for col in cols]
        with b.for_(Level.SERIAL, self._c(0), self._c(product.k), self._c(1), inits=inits, name="k") as loop:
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
        if not apart:
            return loop.results
        return tuple(b.add(carried, part) for carried, part in zip(held.frags, loop.results, strict=True))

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

    @staticmethod
    def _counts(op: Op, params: Sequence[Value]) -> Sequence[Value]:
        """The values of `op` that count from 0: an index of the launch, or an extent of a tensor."""
        if isinstance(op, MakeView):
            return [extent for extent in op.extents if extent in params]
        return op.results if isinstance(op, Index | ViewDim) else ()

    def _nonnegative(self, value: Value) -> bool:
        """Whether a tile start is never negative."""
        least = self._least(value)
        return least is not None and least >= 0

    def _least(self, value: Value) -> int | None:
        """A number the integer `value` never falls below, or None where its operations give none.

        An extent and an index of the launch or of a loop are at least 0."""
        if value in self._counted:
            return 0
        if isinstance(number := self._constants.get(value), int):
            return number
        match self._defs.get(value):
            case Cast(x=x):
                return self._least(x)
            case Select(then=then, other=other):
                return self._least_of(min, then, other)
            case Binary() as op:
                return self._least_result(op)
        return None

    def _least_of(self, combine: Callable[[int, int], int], lhs: Value, rhs: Value) -> int | None:
        """The least of two values put together by `combine`, which rises with both."""
        left, right = self._least(lhs), self._least(rhs)
        return None if left is None or right is None else combine(left, right)

    def _least_result(self, op: Binary) -> int | None:
        """The least result of an integer operation.

        An unsigned remainder is below its divisor whatever it divides, so a dividend that wrapped is no matter."""
        match op.op:
            case Arith.ADD:
                return self._least_of(operator.add, op.lhs, op.rhs)
            case Arith.SUB if op.rhs in self._constants:
                return self._least_of(operator.sub, op.lhs, op.rhs)
            case Arith.MUL | Arith.DIV | Arith.MOD if self._nonnegative(op.rhs):
                wrapped = op.op is Arith.MOD and element(op.lhs.type).kind is Kind.UINT
                return 0 if wrapped or self._nonnegative(op.lhs) else None
        return None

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
        """`acc + lhs @ rhs` with one fused multiply-add per product, in k order: each step multiplies the broadcast
        column k of the left stage by the broadcast row k of the right.

        A float product in the routine's own order is summed from a tile of zeros and joins `acc` after its k loop,
        as `_scalar_products` sums it. Its loop carries `acc` in a pinned or canonical order, which keeps one chain,
        and for integers, which wrap into `acc` the same in any order."""
        b, m, n = self.builder, product.m, product.n
        left, right = self._stage(product, lhs, rhs)
        tile = TileType(product.acc, (m, n))
        zero = self._c(0)
        apart = product.acc.is_float and self.facts.order is ReductionOrder.ROUTINE
        start = b.fill(b.const(0.0, product.acc), (m, n)) if apart else acc
        with b.for_(Level.SERIAL, zero, self._c(product.k), self._c(1), inits=(start,), name="k") as loop:
            k = loop.index
            column = b.make_view(left.ptr, (self._c(m), self._c(n)), (self._c(left.stride), self._c(0)), k)
            row = b.make_view(
                right.ptr, (self._c(m), self._c(n)), (self._c(0), self._c(1)), b.mul(k, self._c(right.stride))
            )
            a = self._as(b.tile_load(column, (zero, zero), (m, n)), tile)
            r = self._as(b.tile_load(row, (zero, zero), (m, n)), tile)
            if product.acc.is_float:
                updated = b.math(Fn.FMA, a, r, loop.carried[0])
            else:
                updated = b.binary(Arith.WADD, loop.carried[0], b.binary(Arith.WMUL, a, r))
            loop.yield_(updated)
        return b.add(acc, loop.results[0]) if apart else loop.results[0]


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


def _placed(op: Op) -> bool:
    """Whether `op` is the fill of a tile its source placed in tensor memory."""
    return isinstance(op, Fill) and dict(op.attrs).get("space") == "tensor_memory"


def _is_replaced(op: Op) -> bool:
    """Whether `op` goes once nothing reads it, since the unit's own code stands in its place.

    Such are the zero fill of an accumulator that now lives in fragments, the load of an operand the unit reads in
    place, and the tiles of a block-scaled product that it read as codes and scales."""
    return isinstance(op, Fill | TileLoad | Scaled | Transpose)


def _is_zero(constant: bool | int | float | str | None) -> bool:
    """Whether a constant is a positive zero, which a fill starts an accumulator from."""
    return isinstance(constant, int | float) and constant == 0 and math.copysign(1.0, constant) > 0
