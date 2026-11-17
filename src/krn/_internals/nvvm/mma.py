"""The matrix product of one warp: `mma.sync.aligned.m16n8k16` with f16 or bf16 operands and f32 accumulators, its
operands loaded from shared memory by `ldmatrix`. The fragment tables are the PTX ISA's: a lane holds the registers
that the `*_elements` methods name, and the tests check that every element of each operand is held exactly once.
Every instruction is an `llvm.nvvm` intrinsic that llvmlite's NVPTX backend compiles to the expected PTX, so no
inline PTX is written."""

from krn.compiler.dtypes import BF16, F16, Dtype
from krn.errors import Span, TargetError

from .address import SHARED_SPACE, TileAddress
from .function import Function
from .llvm_type import TARGET

MMA = "llvm.nvvm.mma.m16n8k16.row.col.{suffix}"
LDMATRIX = "llvm.nvvm.ldmatrix.sync.aligned.m8n8.{count}{transpose}.b16"
MMA_SUFFIX = {F16: "f32.f32", BF16: "bf16"}
A_REGISTER_ORIGIN = ((0, 0), (8, 0), (0, 8), (8, 8))  # the (row, col) of each A register's first element
NOT_COVERED = "the mma.sync m16n8k16 path covers f16 and bf16 operands with f32 accumulators"
OPEN_INSTEAD = "keep the per-element fma fold, which is the matrix product of every other route"
F32_STRUCT = "{float, float, float, float}"
WORD_STRUCT = {"x2": "{i32, i32}", "x4": "{i32, i32, i32, i32}"}


class MatrixUnit:
    """One m16n8k16 product of `dtype` operands into f32 accumulators, printed into `function`."""

    def __init__(self, function: Function, dtype: Dtype, span: Span | None = None) -> None:
        if dtype not in MMA_SUFFIX:
            raise TargetError(f"a matrix product of {dtype}", TARGET, NOT_COVERED, OPEN_INSTEAD, span=span)
        self.function = function
        self.dtype = dtype

    @staticmethod
    def a_elements(lane: int, register: int) -> tuple[tuple[int, int], tuple[int, int]]:
        """The two (row, col) elements of the 16x16 A operand that `lane` holds in `register`, a pair along col."""
        row, col = A_REGISTER_ORIGIN[register]
        group, quad = lane >> 2, lane & 3
        return (group + row, 2 * quad + col), (group + row, 2 * quad + col + 1)

    @staticmethod
    def b_elements(lane: int, register: int) -> tuple[tuple[int, int], tuple[int, int]]:
        """The two (k, n) elements of the 16x8 B operand that `lane` holds in `register`, a pair along k."""
        k, n = 2 * (lane & 3) + 8 * register, lane >> 2
        return (k, n), (k + 1, n)

    @staticmethod
    def c_elements(lane: int, register: int) -> tuple[tuple[int, int]]:
        """The one (row, col) element of the 16x8 f32 accumulator that `lane` holds in `register`."""
        group, quad = lane >> 2, lane & 3
        return ((group + 8 * (register >> 1), 2 * quad + (register & 1)),)

    def load_a(self, shared: TileAddress, lane: str, row0: str, col0: str) -> tuple[str, ...]:
        """The 16x16 block of A at (row0, col0) of a row-major shared tile, by `ldmatrix.x4`. Lane l supplies the row
        `(l & 7) + 8 * ((l >> 3) & 1)` and the column `8 * (l >> 4)`; the four words are the four A registers."""
        row = self._index(lane, 7, row0, 3)
        col = self._index(lane, None, col0, 4)
        words = self._ldmatrix(shared, row, col, "x4", transpose=False)
        return tuple(self._field(words, WORD_STRUCT["x4"], index) for index in range(4))

    def load_b(self, shared: TileAddress, lane: str, row0: str, col0: str, transposed: bool) -> tuple[str, str]:
        """The 16x8 block of B at (row0, col0), by `ldmatrix.x2`. A tile stored [N][K] is read without `.trans`: lane l
        supplies the row n = `l & 7` and the column `8 * ((l >> 3) & 1)`. A tile stored [K][N] is read with `.trans`:
        lane l supplies the row k = `l & 15`."""
        if transposed:
            row, col = self._index(lane, 15, row0, None), col0
        else:
            row, col = self._index(lane, 7, row0, None), self._index(lane, None, col0, 3)
        words = self._ldmatrix(shared, row, col, "x2", transpose=transposed)
        return self._field(words, WORD_STRUCT["x2"], 0), self._field(words, WORD_STRUCT["x2"], 1)

    def multiply(self, a: tuple[str, ...], b: tuple[str, str], c: tuple[str, ...]) -> tuple[str, ...]:
        """The accumulator `c` plus the product of the A words and the B words, as the four f32 registers of the lane.
        f16 words are bitcast to pairs of halves; bf16 words go to the intrinsic as they are."""
        f = self.function
        if self.dtype == F16:
            halves = tuple(("<2 x half>", f.compute(f"bitcast i32 {word} to <2 x half>")) for word in (*a, *b))
        else:
            halves = tuple(("i32", word) for word in (*a, *b))
        accumulators = tuple(("float", value) for value in c)
        result = f.invoke(MMA.format(suffix=MMA_SUFFIX[self.dtype]), F32_STRUCT, (*halves, *accumulators))
        return tuple(self._field(result, F32_STRUCT, index) for index in range(4))

    def store_c(self, shared: TileAddress, lane: str, row0: str, col0: str, values: tuple[str, ...]) -> None:
        """The four f32 registers of `lane` stored at their elements of the 16x8 block at (row0, col0) of a row-major
        f32 tile: register r is row `lane >> 2` plus `8 * (r >> 1)`, column `2 * (lane & 3)` plus `r & 1`, as
        `c_elements` gives them."""
        f = self.function
        group = f.compute(f"lshr i64 {lane}, 2")
        quad = f.compute(f"and i64 {lane}, 3")
        row_base = f.compute(f"add i64 {row0}, {group}")
        col_base = f.compute(f"add i64 {col0}, {f.compute(f'mul i64 {quad}, 2')}")
        for register, value in enumerate(values):
            row = row_base if register < 2 else f.compute(f"add i64 {row_base}, 8")
            col = col_base if register % 2 == 0 else f.compute(f"add i64 {col_base}, 1")
            pointer = f.dialect.typed_pointer(f, SHARED_SPACE, "float", shared.pointer(row, col))
            f.emit(f"store float {value}, {pointer}, align 4")

    def _field(self, value: str, struct: str, index: int) -> str:
        return self.function.compute(f"extractvalue {struct} {value}, {index}")

    def _index(self, lane: str, mask: int | None, origin: str, bit: int | None) -> str:
        """`(lane & mask) + 8 * ((lane >> bit) & 1) + origin`, each lane term left out when its argument is None."""
        f = self.function
        index = origin if mask is None else f.compute(f"add i64 {f.compute(f'and i64 {lane}, {mask}')}, {origin}")
        if bit is None:
            return index
        half = f.compute(f"lshr i64 {lane}, {bit}")
        half = f.compute(f"and i64 {half}, 1")
        scaled = f.compute(f"mul i64 {half}, 8")
        return f.compute(f"add i64 {index}, {scaled}")

    def _ldmatrix(self, shared: TileAddress, row: str, col: str, count: str, transpose: bool) -> str:
        pointer = shared.pointer(row, col)
        name = LDMATRIX.format(count=count, transpose=".trans" if transpose else "")
        return self.function.invoke(name, WORD_STRUCT[count], (("ptr addrspace(3)", pointer),))
