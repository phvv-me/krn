"""The integer matrix product of one warp: `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`, which sm_80 and later
run on s8 operands with s32 accumulators. A lane holds four bytes of the 16x32 A and of the 32x8 B, one register of
four bytes each, and four s32 of the 16x8 accumulator, as the PTX ISA lays them out. The lane loads each byte from
shared memory and packs it, so the layout holds for any tile layout. The intrinsic is
`llvm.nvvm.mma.m16n8k32.row.col.s8`, which llvmlite's NVPTX backend compiles to that instruction for sm_89 (checked on
the Mac by /tmp/krn/lanes2/tile/imma_try.py); the lane tables are checked on a card by
/tmp/krn/lanes2/tile/s8_probe.py.
"""

from krn.compiler.dtypes import Dtype, sint
from krn.errors import Span, TargetError

from .address import SHARED_SPACE, TileAddress
from .function import Function
from .llvm_type import TARGET

MMA = "llvm.nvvm.mma.m16n8k32.row.col.s8"
S32_STRUCT = "{i32, i32, i32, i32}"
NOT_COVERED = "the mma.sync m16n8k32 path covers s8 operands with s32 accumulators"
OPEN_INSTEAD = "keep the per-element fold, which is the integer product of every other route"


class IntegerMatrixUnit:
    """One m16n8k32 product of s8 operands into s32 accumulators, printed into `function`."""

    def __init__(self, function: Function, dtype: Dtype, span: Span | None = None) -> None:
        if dtype != sint(8):
            raise TargetError(f"an integer matrix product of {dtype}", TARGET, NOT_COVERED, OPEN_INSTEAD, span=span)
        self.function = function

    @staticmethod
    def a_element(lane: int, register: int, byte: int) -> tuple[int, int]:
        """The (row, col) of byte `byte` of the A register `register` that `lane` holds: four bytes along columns."""
        return (lane >> 2) + 8 * (register & 1), 16 * (register >> 1) + 4 * (lane & 3) + byte

    @staticmethod
    def b_element(lane: int, register: int, byte: int) -> tuple[int, int]:
        """The (k, col) of byte `byte` of the B register `register` that `lane` holds: four bytes along k."""
        return 16 * register + 4 * (lane & 3) + byte, lane >> 2

    @staticmethod
    def c_element(lane: int, register: int) -> tuple[int, int]:
        """The (row, col) of the s32 accumulator register `register` that `lane` holds."""
        return (lane >> 2) + 8 * (register >> 1), 2 * (lane & 3) + (register & 1)

    def load_a(self, shared: TileAddress, lane: str, row0: str, col0: str) -> tuple[str, str, str, str]:
        """The four A registers of `lane`, in the 16x32 block at (row0, col0) of a row-major s8 shared tile."""
        group, quad = self._lane(lane)
        columns = self.function.compute(f"mul i64 {quad}, 4")
        registers = []
        for register in range(4):
            row = self._sum(row0, group, 8 * (register & 1))
            base = self._sum(col0, columns, 16 * (register >> 1))
            registers.append(self._pack(shared, [(row, self._sum(base, byte)) for byte in range(4)]))
        first, second, third, fourth = registers
        return first, second, third, fourth

    def load_b(self, shared: TileAddress, lane: str, row0: str, col0: str) -> tuple[str, str]:
        """The two B registers of `lane`, in the 32x8 block at (row0, col0) of a tile stored [N][K]: k runs along the
        bytes of a register and n is the lane's group."""
        group, quad = self._lane(lane)
        columns = self.function.compute(f"mul i64 {quad}, 4")
        col = self._sum(col0, group)
        first, second = (
            self._pack(shared, [(self._sum(row0, columns, 16 * register + byte), col) for byte in range(4)])
            for register in range(2)
        )
        return first, second

    def load_c(self, shared: TileAddress, lane: str, row0: str, col0: str) -> tuple[str, str, str, str]:
        """The four s32 accumulator registers of `lane`, in the 16x8 block at (row0, col0) of a row-major s32 tile."""
        first, second, third, fourth = (
            self._word(shared, lane, row0, col0, register, load=True) for register in range(4)
        )
        return first, second, third, fourth

    def store_c(self, shared: TileAddress, lane: str, row0: str, col0: str, values: tuple[str, str, str, str]) -> None:
        """The four s32 accumulator registers of `lane` stored at their elements of the 16x8 block at (row0, col0)."""
        for register, value in enumerate(values):
            self._word(shared, lane, row0, col0, register, load=False, value=value)

    def multiply(
        self, a: tuple[str, str, str, str], b: tuple[str, str], c: tuple[str, str, str, str]
    ) -> tuple[str, str, str, str]:
        """The accumulator `c` plus the product of the A and B registers, as the four s32 registers of the lane."""
        f = self.function
        operands = tuple(("i32", word) for word in (*a, *b, *c))
        result = f.invoke(MMA, S32_STRUCT, operands)
        first, second, third, fourth = (f.compute(f"extractvalue {S32_STRUCT} {result}, {index}") for index in range(4))
        return first, second, third, fourth

    def _lane(self, lane: str) -> tuple[str, str]:
        """The group `lane >> 2` and the quad `lane & 3` of `lane`."""
        f = self.function
        return f.compute(f"lshr i64 {lane}, 2"), f.compute(f"and i64 {lane}, 3")

    def _sum(self, base: str, *terms: str | int) -> str:
        """`base` plus each of `terms` in turn, leaving out the zero constants."""
        total = base
        for term in terms:
            if term != 0:
                total = self.function.compute(f"add i64 {total}, {term}")
        return total

    def _pack(self, shared: TileAddress, origins: list[tuple[str, str]]) -> str:
        """The i32 whose byte `i` is the s8 element at `origins[i]`, each origin a (row, col) of i64 operands."""
        f = self.function
        word = ""
        for index, (row, col) in enumerate(origins):
            pointer = f.dialect.typed_pointer(f, SHARED_SPACE, "i8", shared.pointer(row, col))
            value = f.compute(f"load i8, {pointer}, align 1")
            widened = f.compute(f"zext i8 {value} to i32")
            if index:
                widened = f.compute(f"shl i32 {widened}, {8 * index}")
            word = widened if not word else f.compute(f"or i32 {word}, {widened}")
        return word

    def _word(
        self, shared: TileAddress, lane: str, row0: str, col0: str, register: int, *, load: bool, value: str = ""
    ) -> str:
        """The s32 accumulator element of `register` that `lane` holds, loaded or stored at its place in the tile."""
        f = self.function
        group, quad = self._lane(lane)
        row = self._sum(row0, group, 8 * (register >> 1))
        col = self._sum(col0, f.compute(f"mul i64 {quad}, 2"), register & 1)
        pointer = f.dialect.typed_pointer(f, SHARED_SPACE, "i32", shared.pointer(row, col))
        if load:
            return f.compute(f"load i32, {pointer}, align 4")
        f.emit(f"store i32 {value}, {pointer}, align 4")
        return ""
