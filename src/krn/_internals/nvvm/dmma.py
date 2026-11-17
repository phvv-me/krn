"""The double-precision matrix product of one warp: `mma.sync.aligned.m8n8k4.row.col.f64`, which sm_80 and later run on
f64 operands with f64 accumulators. A lane holds one element of the 8x4 A and of the 4x8 B, and two adjacent elements of
the 8x8 accumulator, as the PTX ISA lays them out. The m8n8k4 form has no ldmatrix, so each lane loads and stores its
own elements from shared memory. The intrinsic is `llvm.nvvm.mma.m8n8k4.row.col.f64`, which llvmlite's NVPTX backend
compiles to that instruction for sm_80 (checked on the Mac); ptxas acceptance and the result are checked on a card by
/tmp/krn/lanes2/tile/dmma_probe.py.
"""

from krn.compiler.dtypes import F64, Dtype
from krn.errors import Span, TargetError

from .address import SHARED_SPACE, TileAddress
from .function import Function
from .llvm_type import TARGET

MMA = "llvm.nvvm.mma.m8n8k4.row.col.f64"
DOUBLE_PAIR = "{double, double}"
NOT_COVERED = "the mma.sync m8n8k4 path covers f64 operands with f64 accumulators"
OPEN_INSTEAD = "keep the per-element fma fold, which is the matrix product of every other route"


class DoubleMatrixUnit:
    """One m8n8k4 product of f64 operands into f64 accumulators, printed into `function`."""

    def __init__(self, function: Function, dtype: Dtype, span: Span | None = None) -> None:
        if dtype != F64:
            raise TargetError(f"a double matrix product of {dtype}", TARGET, NOT_COVERED, OPEN_INSTEAD, span=span)
        self.function = function

    @staticmethod
    def a_element(lane: int) -> tuple[int, int]:
        """The (row, k) element of the 8x4 A operand that `lane` holds: row `lane >> 2`, column `lane & 3`."""
        return lane >> 2, lane & 3

    @staticmethod
    def b_element(lane: int) -> tuple[int, int]:
        """The (k, col) element of the 4x8 B operand that `lane` holds: row `lane & 3`, column `lane >> 2`."""
        return lane & 3, lane >> 2

    @staticmethod
    def c_elements(lane: int) -> tuple[tuple[int, int], tuple[int, int]]:
        """The two (row, col) elements of the 8x8 accumulator that `lane` holds, adjacent along the columns."""
        row, col = lane >> 2, 2 * (lane & 3)
        return (row, col), (row, col + 1)

    def load_a(self, shared: TileAddress, lane: str, row0: str, col0: str) -> str:
        """The A element of `lane` in the 8x4 block at (row0, col0) of a row-major f64 shared tile."""
        f = self.function
        row = f.compute(f"add i64 {row0}, {f.compute(f'lshr i64 {lane}, 2')}")
        return self._load(shared, row, f.compute(f"add i64 {col0}, {f.compute(f'and i64 {lane}, 3')}"))

    def load_b(self, shared: TileAddress, lane: str, row0: str, col0: str) -> str:
        """The B element of `lane` in the 4x8 block at (row0, col0) of a row-major f64 shared tile."""
        f = self.function
        row = f.compute(f"add i64 {row0}, {f.compute(f'and i64 {lane}, 3')}")
        return self._load(shared, row, f.compute(f"add i64 {col0}, {f.compute(f'lshr i64 {lane}, 2')}"))

    def load_c(self, shared: TileAddress, lane: str, row0: str, col0: str) -> tuple[str, str]:
        """The two accumulator elements of `lane` in the 8x8 block at (row0, col0) of a row-major f64 shared tile."""
        row, col = self._c_origin(lane, row0, col0)
        return self._load(shared, row, col), self._load(shared, row, self.function.compute(f"add i64 {col}, 1"))

    def store_c(self, shared: TileAddress, lane: str, row0: str, col0: str, values: tuple[str, str]) -> None:
        """The two accumulator values of `lane` stored at their elements of the 8x8 block at (row0, col0)."""
        f = self.function
        row, col = self._c_origin(lane, row0, col0)
        for offset, value in enumerate(values):
            column = col if offset == 0 else f.compute(f"add i64 {col}, 1")
            pointer = f.dialect.typed_pointer(f, SHARED_SPACE, "double", shared.pointer(row, column))
            f.emit(f"store double {value}, {pointer}, align 8")

    def multiply(self, a: str, b: str, c: tuple[str, str]) -> tuple[str, str]:
        """The accumulator `c` plus the warp's product of the A and B elements, as the two f64 elements of the lane."""
        f = self.function
        result = f.invoke(MMA, DOUBLE_PAIR, (("double", a), ("double", b), ("double", c[0]), ("double", c[1])))
        return f.compute(f"extractvalue {DOUBLE_PAIR} {result}, 0"), f.compute(
            f"extractvalue {DOUBLE_PAIR} {result}, 1"
        )

    def _c_origin(self, lane: str, row0: str, col0: str) -> tuple[str, str]:
        """The (row, col) of the first accumulator element of `lane`: row `lane >> 2`, column `2 * (lane & 3)`."""
        f = self.function
        row = f.compute(f"add i64 {row0}, {f.compute(f'lshr i64 {lane}, 2')}")
        quad = f.compute(f"and i64 {lane}, 3")
        return row, f.compute(f"add i64 {col0}, {f.compute(f'mul i64 {quad}, 2')}")

    def _load(self, shared: TileAddress, row: str, col: str) -> str:
        f = self.function
        pointer = f.dialect.typed_pointer(f, SHARED_SPACE, "double", shared.pointer(row, col))
        return f.compute(f"load double, {pointer}, align 8")
