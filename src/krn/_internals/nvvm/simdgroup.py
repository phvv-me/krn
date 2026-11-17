"""The simdgroup matrix of Apple's AIR: 8x8 blocks held by one simdgroup, loaded and stored from threadgroup memory and
multiplied into float32 accumulators. A simdgroup's lanes hold no element of a block that the tile layout names, so the
blocks are read and written through memory only, never through a lane's registers.

The symbols are the ones Apple's own libraries call (`air.simdgroup_matrix_8x8_*`). The pairing of the two `<2 x i64>`
operands of a load and a store follows Apple's call sites and is checked by the differential test on the M4 Pro.
Operands are float16 blocks, or float32 blocks under reproducibility=native (the planner keeps other modes on the fold).
"""

from krn.compiler.dtypes import F16, F32, Dtype
from krn.errors import Span

from ...compiler.matrix import MMA_COLS, MMA_ROWS
from .address import SHARED_SPACE, TileAddress
from .distribute import Fragment, block_origin
from .function import Function

BLOCK = 8  # the side of one simdgroup matrix
ZERO = "zeroinitializer"  # an all-zero accumulator, which Apple's calls pass as their starting value
STORE = "air.simdgroup_matrix_8x8_store.v64f32.p3f32"  # threadgroup stores are not in Apple's libraries: see the probe
DEVICE_STORE = "air.simdgroup_matrix_8x8_store.v64f32.p1f32"  # the same store into device memory
# The load and multiply symbols of each operand dtype: the block's LLVM element and vector, and Apple's names for them.
BLOCKS = {
    F16: ("half", "<64 x half>", "air.simdgroup_matrix_8x8_load.v64f16.p3f16", "v64f32.v64f16.v64f16.v64f32"),
    F32: ("float", "<64 x float>", "air.simdgroup_matrix_8x8_load.v64f32.p3f32", "v64f32.v64f32.v64f32.v64f32"),
}


class Accumulators:
    """The float32 accumulators that the simdgroups of a block keep for one tile variable across its dots, with no
    product tile between two dots. A simdgroup takes `fragment.per_warp` of the tile's 16x8 blocks, each as two 8x8
    blocks, and each 8x8 block is one local of the function: `names`, in block order."""

    def __init__(self, function: Function, name: str, fragment: Fragment) -> None:
        self.function, self.fragment = function, fragment
        self.names = tuple(f"{name}.simd.{index}" for index in range(fragment.per_warp * (MMA_ROWS // BLOCK)))
        for local in self.names:
            function.local(local, "<64 x float>")

    def origins(self, warp: str) -> tuple[tuple[str, str], ...]:
        """The (row, column) i64 operands of the first element of each block `warp` keeps, in `names` order.
        The warps take the 16x8 blocks in turn (`block_origin`). When the warps divide a row of blocks, a block's row
        is a constant and its column is the warp's plus a constant, so equal coordinates are equal operands, and a
        caller that loads operand blocks by coordinate loads each one once."""
        f, fragment = self.function, self.fragment
        per_row, halves = fragment.shape[1] // MMA_COLS, range(0, MMA_ROWS, BLOCK)
        origins: list[tuple[str, str]] = []
        if per_row % fragment.warps:
            for step in range(fragment.per_warp):
                row, col = block_origin(f, fragment, warp, str(step))
                origins += [(f.compute(f"add i64 {row}, {half}"), col) for half in halves]
            return tuple(origins)
        columns = {0: f.compute(f"mul i64 {warp}, {MMA_COLS}")}
        for step in range(fragment.per_warp):
            block_row, offset = divmod(step * fragment.warps, per_row)
            if offset not in columns:
                columns[offset] = f.compute(f"add i64 {columns[0]}, {offset * MMA_COLS}")
            origins += [(str(block_row * MMA_ROWS + half), columns[offset]) for half in halves]
        return tuple(origins)


class SimdgroupMatrix:
    """The 8x8 blocks of one function: loads and stores of a block at (row, col) of a row-major shared tile, and the
    multiply-accumulate of blocks of one operand dtype into float32 accumulators. `stride` is a tile's row length in
    elements."""

    def __init__(self, function: Function, operand: Dtype, span: Span | None) -> None:
        if operand not in BLOCKS:
            raise ValueError(f"no simdgroup block of {operand}; the blocks are float16 and float32")
        self.function = function
        self.element, self.vector, self.load_symbol, self.multiply_suffix = BLOCKS[operand]
        self.span = span

    def load(self, shared: TileAddress, row: str, col: str, stride: int) -> str:
        """The block at (row, col) of `shared`, read with `stride` elements from one row to the next."""
        return self.function.invoke(
            self.load_symbol, self.vector, (self._pointer(shared, row, col, self.element), *self._layout(stride))
        )

    def store(self, value: str, shared: TileAddress, row: str, col: str, stride: int) -> None:
        """The float32 block `value` stored at (row, col) of `shared`, with `stride` elements from row to row."""
        self.function.invoke(
            STORE, "void", (("<64 x float>", value), self._pointer(shared, row, col, "float"), *self._layout(stride))
        )

    def store_device(self, value: str, pointer: str, stride: str) -> None:
        """Stores the float32 block `value` at `pointer`, the typed pointer operand of its first element.
        The tensor's rows are `stride` elements apart (an i64 operand) and its columns one element apart."""
        f = self.function
        kind, first = pointer.rsplit(" ", 1)
        steps = f.compute(f"insertelement <2 x i64> <i64 undef, i64 {BLOCK}>, i64 {stride}, i32 0")
        column = f.compute(f"insertelement <2 x i64> <i64 1, i64 undef>, i64 {stride}, i32 1")
        operands = (("<64 x float>", value), (kind, first), ("<2 x i64>", steps), ("<2 x i64>", column))
        f.invoke(DEVICE_STORE, "void", (*operands, ("<2 x i64>", ZERO)))

    def multiply_accumulate(self, left: str, right: str, accumulator: str) -> str:
        """`accumulator` plus `left` times `right`, into a float32 block."""
        return self.function.invoke(
            f"air.simdgroup_matrix_8x8_multiply_accumulate.{self.multiply_suffix}",
            "<64 x float>",
            (
                (self.vector, left),
                (self.vector, right),
                ("<64 x float>", accumulator),
            ),
        )

    def _pointer(self, shared: TileAddress, row: str, col: str, element: str) -> tuple[str, str]:
        """The (type, value) operand of the element at (row, col) of `shared`, as a pointer to `element`s of the shared
        space; the address is the byte pointer the tile gives, reinterpreted as the element type."""
        f = self.function
        typed = f.dialect.element_type(SHARED_SPACE, element)
        return typed, f.compute(f"bitcast {f.dialect.pointer(SHARED_SPACE)} {shared.pointer(row, col)} to {typed}")

    @staticmethod
    def _layout(stride: int) -> tuple[tuple[str, str], tuple[str, str], tuple[str, str]]:
        """The three `<2 x i64>` operands after the pointer: the pair of element steps (`stride` from row to row, and
        the block side), then the step pair of a unit column, and the zero origin. Apple's call sites pass them so."""
        return (
            ("<2 x i64>", f"<i64 {stride}, i64 {BLOCK}>"),
            ("<2 x i64>", f"<i64 1, i64 {stride}>"),
            ("<2 x i64>", ZERO),
        )
