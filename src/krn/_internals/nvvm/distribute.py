from math import prod

from ...compiler.dtypes import BF16, F16, F32
from ...compiler.ir import (
    Binary,
    Bitcast,
    Blocked,
    Cast,
    Expr,
    FromFragment,
    Intrinsic,
    Local,
    Math,
    Reduce,
    Reduction,
    Relayout,
    Select,
    TileLoad,
    TileType,
    Truncate,
    Unary,
    Var,
    is_elementwise,
)
from ...compiler.lanes import Layout, LayoutKind, keepdims_broadcast
from ...compiler.layout import WARP_LANES
from ...compiler.matrix import MMA_COLS, MMA_ROWS
from ...compiler.validity import children
from ...frontend.blocks import BLOCK_TEMPLATES, BlockKind
from ..dataclass import value
from .function import Function

TREE_DTYPES = (F16, BF16, F32)


class Distribution:
    """The elements that one lane of a group holds, one per register, under a layout."""

    def __init__(self, function: Function, lane: str, layout: Layout) -> None:
        self.function = function
        self.lane = lane
        self.layout = layout

    def position(self, register: int | str) -> str:
        """The row-major position of the element this lane holds in `register`, the position `Layout.position` gives,
        as an i64 operand. A register is a constant or an i64 operand, such as a loop counter."""
        f, layout = self.function, self.layout
        run = self.lane if layout.lane_stride == 1 else f.compute(f"mul i64 {self.lane}, {layout.lane_stride}")
        if isinstance(register, int):
            offset = register * layout.register_stride
            return run if offset == 0 else f.compute(f"add i64 {run}, {offset}")
        scaled = register if layout.register_stride == 1 else f.compute(f"mul i64 {register}, {layout.register_stride}")
        return f.compute(f"add i64 {run}, {scaled}")

    def coordinates(self, register: int | str) -> tuple[str, ...]:
        """The coordinates of the element this lane holds in `register`, as i64 operands in the tile's axis order."""
        return self.unravel(self.position(register))

    def unravel(self, position: str) -> tuple[str, ...]:
        """The coordinates of the row-major `position` (an i64 operand) in the tile's axis order."""
        return _unravel(self.function, position, self.layout.shape[1:])


@value
class Fragment:
    """The C tile of a matrix product, `shape` as (rows, columns), in the registers of the warps of a block: each warp
    takes `per_warp` of the tile's 16x8 blocks in row-major order, and a lane holds four registers of each block."""

    shape: tuple[int, int]
    warps: int

    @property
    def per_warp(self) -> int:
        return (self.shape[0] // MMA_ROWS) * (self.shape[1] // MMA_COLS) // self.warps

    @property
    def registers(self) -> int:
        return 4 * self.per_warp

    @property
    def elements(self) -> int:
        return self.shape[0] * self.shape[1]


class FragmentDistribution:
    """The elements that one lane of a block holds in a matrix fragment, one per register: register `4 * step + r` is
    register r of the block at `step`, which `MMAProduct.c_elements` places at the lane's row and column."""

    def __init__(self, function: Function, lane: str, fragment: Fragment) -> None:
        self.function = function
        self.lane = lane
        self.fragment = fragment

    def position(self, register: str) -> str:
        """The row-major position of the element this lane holds in `register`, as an i64 operand."""
        f, n = self.function, self.fragment.shape[1]
        warp = f.compute(f"udiv i64 {self.lane}, {WARP_LANES}")
        thread = f.compute(f"urem i64 {self.lane}, {WARP_LANES}")
        group = f.compute(f"udiv i64 {thread}, 4")
        quad = f.compute(f"urem i64 {thread}, 4")
        step = f.compute(f"lshr i64 {register}, 2")
        within = f.compute(f"and i64 {register}, 3")
        row0, col0 = block_origin(f, self.fragment, warp, step)
        row = f.compute(f"add i64 {row0}, {group}")
        row = f.compute(f"add i64 {row}, {f.compute(f'mul i64 {f.compute(f"lshr i64 {within}, 1")}, {MMA_ROWS // 2}')}")
        col = f.compute(f"add i64 {col0}, {f.compute(f'mul i64 {quad}, 2')}")
        col = f.compute(f"add i64 {col}, {f.compute(f'and i64 {within}, 1')}")
        return f.compute(f"add i64 {f.compute(f'mul i64 {row}, {n}')}, {col}")

    def unravel(self, position: str) -> tuple[str, ...]:
        """The coordinates of the row-major `position` (an i64 operand) in the tile's axis order."""
        return _unravel(self.function, position, self.fragment.shape[1:])


def block_origin(function: Function, fragment: Fragment, warp: str, step: str) -> tuple[str, str]:
    """The row and column of the first element of the block that `warp` takes at `step`. The blocks are numbered in
    row-major order and the warps take them in turn, so step `s` of warp `w` is block `w + s * warps`."""
    f = function
    index = f.compute(f"add i64 {warp}, {f.compute(f'mul i64 {step}, {fragment.warps}')}")
    per_row = fragment.shape[1] // MMA_COLS
    row = f.compute(f"mul i64 {f.compute(f'udiv i64 {index}, {per_row}')}, {MMA_ROWS}")
    col = f.compute(f"mul i64 {f.compute(f'urem i64 {index}, {per_row}')}, {MMA_COLS}")
    return row, col


def _unravel(function: Function, position: str, extents: tuple[int, ...]) -> tuple[str, ...]:
    """The coordinates of the row-major `position` (an i64 operand) in a tile whose later axes are `extents`."""
    coordinates: list[str] = []
    for extent in reversed(extents):
        coordinates.append(function.compute(f"urem i64 {position}, {extent}"))
        position = function.compute(f"udiv i64 {position}, {extent}")
    coordinates.append(position)
    return tuple(reversed(coordinates))


def in_place(expr: Expr, distributed: frozenset[str]) -> bool:
    """Whether the lane that holds an element of `expr` computes it from its own registers.
    That is a distributed variable, an elementwise node, whose operands are read at the element's coordinates when
    they have its shape, or a tile load, which the lane reads from the tensor at the element's coordinates. Any other
    statement runs replicated: every lane computes every element."""
    match expr:
        case Var(type=TileType()):
            return expr.name in distributed
        case TileLoad():
            return True
        case (
            Binary()
            | Bitcast()
            | Cast()
            | FromFragment()
            | Local()
            | Math()
            | Relayout()
            | Select()
            | Truncate()
            | Unary()
        ):
            return not untabled(expr)
        case Intrinsic() if is_elementwise(expr):
            return not untabled(expr)
    return False


def reads_in_place(reduce: Reduce, lanes: int, sequential: bool) -> bool:
    """Whether the lane tree of `reduce` reads its operand from the registers of the lane that folds it. The operand is
    cyclic, the reduction folds its last axis, and either each row fills whole lanes (`cols % lanes == 0`) or the
    operand is a single row, whose padding the tree folds as invalid. Then lane t holds, for row i, the registers from
    i * ceil(cols / lanes) on: the elements t, t + lanes, ... of that row, which `LaneTree` deals it in index order. A
    `sequential` block folds each row on its thread, so no reduction reads in place there."""
    tile = reduce.operand.type
    tree = reduce.acc in TREE_DTYPES or reduce.op is Reduction.COUNT
    if sequential or not isinstance(tile, TileType) or tile.layout is not LayoutKind.CYCLIC or not tree:
        return False
    *leading, cols = tile.shape
    return reduce.axis == len(tile.shape) - 1 and (prod(leading) == 1 or cols % lanes == 0)


def _fits(tile: TileType, frame: TileType | None) -> bool:
    """Whether a variable of `tile` is read in place from a frame of `frame`: the same layout, and the same shape or a
    keepdims broadcast of it, whose lane holds the row it reads."""
    return (
        frame is not None
        and tile.layout == frame.layout
        and (tile.shape == frame.shape or keepdims_broadcast(tile.shape, frame.shape))
    )


def untabled(expr: Expr, local: bool = False) -> bool:
    """Whether `expr` holds a collective that a register frame would reach per element: a shape-keeping block at any
    depth, and any block or reduction under a `Local`. The tables of `Tiles` compute every other reduction in uniform
    loops before the frames, so only these lanes would reach their collective at different elements."""
    match expr:
        case Blocked(template=template) if local or BLOCK_TEMPLATES[template].kind is BlockKind.KEEP:
            return True
        case Reduce() if local:
            return True
    return any(untabled(child, local or isinstance(expr, Local)) for child in children(expr))
