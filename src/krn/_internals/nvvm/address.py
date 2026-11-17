"""The shared-memory address of one element of a tile, printed as IR: the row-major byte offset under the tile's row
stride, with the XOR swizzle of its word applied as `SharedLayout` places it, so the printed address is the one the
compile-time bank check verified."""

from abc import ABC, abstractmethod

from krn.compiler.layout import WORD_BYTES, SharedLayout

from .function import Function
from .pointer import Pointer
from .shared_arrays import SharedArrays

SHARED_SPACE = 3
SHARED = Pointer.of(SHARED_SPACE)
BYTE_WORD_SHIFT = 2  # a shared word is four bytes


class TileAddress(ABC):
    """The shared pointers of the elements of one block-shared tile, by row and column."""

    @abstractmethod
    def pointer(self, row: str, col: str) -> str:
        """The shared pointer of the element at (row, col), each an i64 operand, as a bare value name."""


class SharedAddress(TileAddress):
    """The pointers of the elements of one shared tile, from the tile's module global and its layout."""

    def __init__(self, function: Function, symbol: str, layout: SharedLayout, arrays: SharedArrays) -> None:
        self.function = function
        self.symbol = symbol
        self.layout = layout
        self.arrays = arrays

    def pointer(self, row: str, col: str) -> str:
        """The shared pointer of the element at (row, col), each an i64 operand, as a bare value name of the byte
        pointer `dialect.pointer(SHARED_SPACE)`, which the access reinterprets as its element type."""
        f, swizzle = self.function, self.layout.swizzle
        byte = self._byte(row, col)
        word = f.compute(f"lshr i64 {byte}, {BYTE_WORD_SHIFT}")
        within = f.compute(f"and i64 {byte}, {WORD_BYTES - 1}")
        if swizzle.bits:
            word = self._swizzle(word)
        address = f.compute(f"shl i64 {word}, {BYTE_WORD_SHIFT}")
        address = f.compute(f"add i64 {address}, {within}")
        base = f.dialect.pointer(SHARED_SPACE)
        return f.compute(f"getelementptr i8, {base} {self.arrays.operand(self.symbol)}, i64 {address}")

    def _byte(self, row: str, col: str) -> str:
        f = self.function
        row_offset = f.compute(f"mul i64 {row}, {self.layout.swizzle.row_stride}")
        col_offset = f.compute(f"mul i64 {col}, {self.layout.shape.elem_bytes}")
        return f.compute(f"add i64 {row_offset}, {col_offset}")

    def _swizzle(self, word: str) -> str:
        """`word ^ (((word >> (base + shift)) & mask) << base)`: the XOR of `Swizzle.word`, with constant shifts."""
        f, swizzle = self.function, self.layout.swizzle
        flipped = f.compute(f"lshr i64 {word}, {swizzle.base + swizzle.shift}")
        masked = f.compute(f"and i64 {flipped}, {(1 << swizzle.bits) - 1}")
        moved = f.compute(f"shl i64 {masked}, {swizzle.base}")
        return f.compute(f"xor i64 {word}, {moved}")
