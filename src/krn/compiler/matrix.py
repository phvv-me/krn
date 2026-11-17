"""Matrix-unit routes, fragment frames and block-shared staging budgets, independent of the text emitters."""

import math

from krn._internals.dataclass import value

from .contract import ReductionOrder
from .dtypes import BF16, F16, F32, Dtype, fp
from .ir import Accumulate, Expr, Fill, RingRead, Stmt, TileAssign, TileStore, TileType, Var, mentions
from .lanes import lane_map
from .layout import WARP_LANES, Shape, SharedLayout
from .validity import children, walk

FP8 = (fp(4, 3), fp(5, 2))
FP8_TARGETS = "sm_89, sm_90a, sm_100a, sm_120a"


def pipeline_stages(stage_bytes: int, budget: int, body: tuple[Stmt, ...], ringed: tuple[Expr, ...]) -> int:
    """The most copy-ring stages, at most four as the schedule space allows, whose ring and the products of `body` fit
    `budget` bytes of block-shared memory, where a product takes what the ring leaves; 0 when not even two do."""
    return next(
        (s for s in (4, 3, 2) if s * stage_bytes + product_staging(body, budget - s * stage_bytes, ringed) <= budget),
        0,
    )


MMA_ROWS, MMA_COLS, MMA_DEPTH = 16, 8, 16  # the shape of one product: rows of A and C, columns of B and C, and k
MATRIX_DTYPES = frozenset({F16, BF16})  # the operand dtypes the m16n8k16 product covers, with float32 accumulators
ROUTE_MMA, ROUTE_FMA = "mma", "fma"  # the routes of a dot: the matrix unit's product tile, and the per-element fold


@value
class ProductPlan:
    """The route of one product, why it takes it, and the block-shared bytes its statement takes: its operand stages,
    and its product tile when its accumulator keeps no fragments."""

    route: str
    why: str
    bytes: int


def plane(shape: tuple[int, ...], elem_bytes: int) -> tuple[SharedLayout, int]:
    """The shared layout of a tile's plane, whose last axis is the columns and whose other axes flatten into rows, and
    the bytes that plane takes."""
    rows, cols = math.prod(shape[:-1]), shape[-1]
    layout = SharedLayout.infer(Shape(rows=rows, cols=cols, elem_bytes=elem_bytes), ())
    return layout, rows * layout.swizzle.row_stride


def scratch_shape(lanes: int) -> tuple[int, int]:
    """The shape of the scratch a block of `lanes` threads keeps for its simdgroup accumulators.
    It is one 8x8 block per warp, one above the other."""
    return (lanes // WARP_LANES) * 8, 8


def stage_key(expr: Expr) -> int | str:
    """The key of the stage of `expr` in a statement: a variable's name, which its readers share, or else its node."""
    return expr.name if isinstance(expr, Var) else id(expr)


def operand_stage_bytes(expr: Expr, ringed: tuple[Expr, ...] = ()) -> int:
    """The block-shared bytes a product operand takes as a stage.
    The stage holds its values, zero where invalid, with no validity array. A copy ring's operand is read from its ring
    slot, and an operand of `ringed` is the one the ring will read, so neither takes a stage; neither does an empty
    operand."""
    tile = expr.type
    if isinstance(expr, RingRead) or expr in ringed or not isinstance(tile, TileType) or 0 in tile.shape:
        return 0
    return plane(tile.shape, tile.dtype.storage_bytes)[1]


def product_staging(body: tuple[Stmt, ...], budget: int, ringed: tuple[Expr, ...]) -> int:
    """The block-shared bytes the product statements of `body` take, planned as the printer plans them on whole warps
    under the routine order, the case the matrix unit runs. Other staged tiles are reserved at print time, and refused
    by name when they do not fit."""
    planned = plan_products(
        body, lanes=WARP_LANES, order=ReductionOrder.ROUTINE, budget=budget, distributed=frozenset(), ringed=ringed
    )
    return planned.bytes


@value
class Products:
    """The routes and frames of the products of one body, planned in print order: `plans` by the identity of each
    `Accumulate`, `fragments` the accumulators that keep their elements in matrix fragments, `decisions` the rows that
    say each route and frame, and `bytes` the block-shared bytes the products take."""

    plans: dict[int, ProductPlan]
    fragments: frozenset[str]
    decisions: tuple[tuple[str, str, str], ...]
    bytes: int


def plan_products(
    body: tuple[Stmt, ...],
    *,
    lanes: int,
    order: ReductionOrder,
    budget: int,
    distributed: frozenset[str],
    ringed: tuple[Expr, ...] = (),
    matrix_dtypes: frozenset[Dtype] = MATRIX_DTYPES,
    matrix_fragments: bool = True,
    fragment_tile: bool = False,
) -> Products:
    """The routes and frames of the products of `body`, planned in print order against `budget` block-shared bytes. An
    accumulator keeps one frame: when any of its dots cannot take the matrix unit, every dot of it takes the fma fold.
    An accumulator that only its own dots read keeps its elements in matrix fragments, with no product tile, where the
    printer has such fragments (`matrix_fragments`). Any other accumulator adds each product through a product tile.
    `matrix_dtypes` are the operand dtypes the target's printer takes on its matrix unit, empty where it has none.
    `fragment_tile` says the unit's fragments are blocks no lane can read, as a simdgroup's are, so the fragment
    accumulators take one scratch block per warp of block-shared memory (`scratch_shape`), through which a block that
    cannot stay in the unit is filled or stored."""
    return _Planner(
        body, lanes, order, budget, distributed, ringed, matrix_dtypes, matrix_fragments, fragment_tile
    ).plan()


def _dot_route(
    stmt: Accumulate, tile: TileType, *, lanes: int, order: ReductionOrder, matrix_dtypes: frozenset[Dtype]
) -> tuple[str, str]:
    """The route a dot takes before the block-shared budget is counted: the matrix unit when whole m16n8k16 blocks of
    operands in `matrix_dtypes` fold into float32 accumulators, whose blocks split evenly over the warps under the
    routine order."""
    if not matrix_dtypes:
        return ROUTE_FMA, "this target's printer has no matrix unit product for this dot, so the fma fold computes it"
    if len(tile.shape) != 2 or len(stmt.lhs.shape) != 2:
        return ROUTE_FMA, f"the product is {len(tile.shape)}-dimensional, and the unit prints 2-dimensional ones"
    (m, n), k = tile.shape, stmt.lhs.shape[1]
    dtype = stmt.lhs.dtype
    if order is not ReductionOrder.ROUTINE:
        return ROUTE_FMA, f"the reduction order is {order}, and the unit sums in its own order"
    if dtype not in matrix_dtypes or stmt.rhs.dtype != dtype:
        takes = " or ".join(sorted(str(d) for d in matrix_dtypes))
        return ROUTE_FMA, f"the operands are {dtype} and {stmt.rhs.dtype}, and this target's unit takes {takes}"
    if tile.dtype != F32:
        return ROUTE_FMA, f"the accumulator is {tile.dtype}, and the unit accumulates in float32"
    if stmt.lhs.shape != (m, k) or stmt.rhs.shape != (k, n):
        return ROUTE_FMA, f"the operands {stmt.lhs.shape} and {stmt.rhs.shape} are not a product of {m}x{n}"
    if min(m, n, k) <= 0 or m % MMA_ROWS or n % MMA_COLS or k % MMA_DEPTH:
        return ROUTE_FMA, (
            f"the product {m}x{n} over k={k} is not whole m16n8k16 blocks, which need m a multiple of {MMA_ROWS}, "
            f"n of {MMA_COLS} and k of {MMA_DEPTH}"
        )
    if lanes % WARP_LANES:
        return ROUTE_FMA, f"{lanes} threads are not whole warps of {WARP_LANES} lanes"
    blocks, warps = (m // MMA_ROWS) * (n // MMA_COLS), lanes // WARP_LANES
    if blocks % warps:
        return ROUTE_FMA, f"the product's {blocks} blocks do not split evenly over {warps} warps"
    return ROUTE_MMA, f"whole m16n8k16 blocks of {dtype} operands into float32 accumulators, on whole warps"


def _operand_bytes(stmt: Accumulate, ringed: tuple[Expr, ...]) -> int:
    """The block-shared bytes the operands of `stmt` take as stages, the right one taking none when it is the left."""
    rhs = 0 if stage_key(stmt.rhs) == stage_key(stmt.lhs) else operand_stage_bytes(stmt.rhs, ringed)
    return operand_stage_bytes(stmt.lhs, ringed) + rhs


def _product_bytes(tile: TileType) -> int:
    """The block-shared bytes of the float32 product tile of a 2-dimensional accumulator, else none."""
    return plane(tile.shape, F32.storage_bytes)[1] if len(tile.shape) == 2 else 0


def _fragment_names(body: tuple[Stmt, ...]) -> frozenset[str]:
    """The accumulators that only their own dots read: each one's `Accumulate`s, its zero init as a `Fill`, and stores
    of the variable itself. Any other statement that reads one reads its elements in that statement's frame."""
    accumulated = {stmt.acc.name for stmt in walk(body) if isinstance(stmt, Accumulate)}
    return frozenset(name for name in accumulated if not any(_reads_elsewhere(stmt, name) for stmt in walk(body)))


def _reads_elsewhere(stmt: Stmt, name: str) -> bool:
    """Whether `stmt` reads the tile variable `name` other than as its own dot, zero init or store."""
    if isinstance(stmt, Accumulate):
        return any(mentions(operand, name) for operand in (stmt.lhs, stmt.rhs))
    if isinstance(stmt, TileAssign) and stmt.var.name == name:
        return not isinstance(stmt.value, Fill)
    if isinstance(stmt, TileStore) and isinstance(stmt.value, Var) and stmt.value.name == name:
        return False
    return any(mentions(child, name) for child in children(stmt))


class _Planner:
    """Plans the products of one body for `plan_products`: each dot in print order, against the block-shared bytes the
    dots before it took. A dot that cannot take the matrix unit demotes its accumulator, whose earlier dots give back
    their product tiles and fold instead."""

    def __init__(
        self,
        body: tuple[Stmt, ...],
        lanes: int,
        order: ReductionOrder,
        budget: int,
        distributed: frozenset[str],
        ringed: tuple[Expr, ...],
        matrix_dtypes: frozenset[Dtype],
        matrix_fragments: bool,
        fragment_tile: bool,
    ) -> None:
        self.body, self.lanes, self.order, self.budget = body, lanes, order, budget
        self.distributed, self.ringed, self.matrix_dtypes = distributed, ringed, matrix_dtypes
        self.fragment_tile = fragment_tile
        self.fragmentable = _fragment_names(body) if matrix_fragments else frozenset()
        self.dots: list[
            tuple[Accumulate, TileType]
        ] = []  # every dot of the body in print order, with its accumulator's type
        self.plans: dict[int, ProductPlan] = {}
        self.held: dict[
            str, list[tuple[Accumulate, int, int]]
        ] = {}  # the matrix-unit dots of each accumulator, with their operand and product bytes
        self.demoted: dict[str, str] = {}  # the reason each accumulator takes the fma fold for all its dots
        scratch = fragment_tile and bool(self.fragmentable)  # the scratch blocks are reserved before any dot is planned
        self.spent = plane(scratch_shape(lanes), F32.storage_bytes)[1] if scratch else 0

    def plan(self) -> Products:
        for stmt in walk(self.body):
            if isinstance(stmt, Accumulate) and isinstance(tile := stmt.acc.type, TileType):
                self.dots.append((stmt, tile))
        for stmt, tile in self.dots:
            self._dot(stmt, tile)
        return Products(
            plans=self.plans,
            fragments=self.fragmentable.difference(self.demoted),
            decisions=self._decisions(),
            bytes=self.spent,
        )

    def _dot(self, stmt: Accumulate, tile: TileType) -> None:
        name = stmt.acc.name
        operands = _operand_bytes(stmt, self.ringed)
        product = 0 if name in self.fragmentable else _product_bytes(tile)
        if name in self.demoted:
            self._fma(stmt, operands, f"the accumulator {name} takes the fma fold for all its dots")
            return
        route, why = _dot_route(stmt, tile, lanes=self.lanes, order=self.order, matrix_dtypes=self.matrix_dtypes)
        room = self.spent + operands + product
        if route == ROUTE_MMA and room > self.budget:
            staged = " and product tile" if product else ""
            route = ROUTE_FMA
            why = f"the staging so far and its operands{staged} need {room} bytes, and the block has {self.budget}"
        if route == ROUTE_FMA:
            self._demote(name, why)
            self._fma(stmt, operands, why)
            return
        self.spent += operands + product
        self.held.setdefault(name, []).append((stmt, operands, product))
        self.plans[id(stmt)] = ProductPlan(route=route, why=why, bytes=operands + product)

    def _demote(self, name: str, why: str) -> None:
        """Takes the dots of `name` already planned to the fma fold, giving back their product tiles."""
        self.demoted[name] = why
        for stmt, operands, product in self.held.pop(name, []):
            self.spent -= product
            self.plans[id(stmt)] = ProductPlan(
                route=ROUTE_FMA,
                why=f"the accumulator {name} takes the fma fold for all its dots: {why}",
                bytes=operands,
            )

    def _fma(self, stmt: Accumulate, operands: int, why: str) -> None:
        self.spent += operands
        self.plans[id(stmt)] = ProductPlan(route=ROUTE_FMA, why=why, bytes=operands)

    def _decisions(self) -> tuple[tuple[str, str, str], ...]:
        """The row of each dot's route in print order, then the row of each accumulator's frame."""
        rows = [
            (f"dot {tile.shape} at line {stmt.span.line}", self.plans[id(stmt)].route, self.plans[id(stmt)].why)
            for stmt, tile in self.dots
        ]
        first: dict[str, TileType] = {}
        for stmt, tile in self.dots:
            first.setdefault(stmt.acc.name, tile)
        rows += [(f"accumulator {name}", *self._frame(name, tile)) for name, tile in first.items()]
        return tuple(rows)

    def _frame(self, name: str, tile: TileType) -> tuple[str, str]:
        """The frame of an accumulator, and the reason for it."""
        if name in self.demoted:
            return self._lanes(name, tile), f"a dot takes the fma fold: {self.demoted[name]}"
        if name in self.fragmentable and self.fragment_tile:
            blocks = math.prod(tile.shape) // 64 // (self.lanes // WARP_LANES)
            return (
                f"simdgroup accumulators (8x8), {blocks} per simdgroup",
                "every dot takes the matrix unit, and each simdgroup keeps its blocks across the k loop",
            )
        if name in self.fragmentable:
            per_lane = math.prod(tile.shape) // self.lanes
            return (
                f"mma C fragment (m16n8), {per_lane} registers per lane",
                "every dot takes the matrix unit, and each warp keeps its blocks in registers across the k loop",
            )
        return self._lanes(name, tile), "its elements are read outside its own dots, so each dot adds a product tile"

    def _lanes(self, name: str, tile: TileType) -> str:
        if name not in self.distributed:
            return f"replicated, {math.prod(tile.shape)} elements in every lane"
        registers = lane_map(tile.layout, tile.shape, self.lanes).registers
        return f"lanes of the tile layout, {registers} registers per lane"
