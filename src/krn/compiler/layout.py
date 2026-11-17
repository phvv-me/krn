"""The shared-memory layout of a tile: its logical shape, the lane distribution of each instruction that reads it, and
the row padding or XOR swizzle that keeps those reads free of bank conflicts. The three are separate values, so padding
or a swizzle changes where a word lives without moving any element or lane.

Shared memory has 32 banks of 4-byte words, so a row stride repeats its bank pattern every 128 bytes. A phase, the
bytes one instruction reads in one wavefront, is conflict free when no bank serves two different words. A word that
several lanes read counts once.
"""

import math
from collections import Counter
from collections.abc import Iterator, Sequence

from krn._internals.dataclass import value

BANKS = 32
WORD_BYTES = 4
WINDOW_BYTES = BANKS * WORD_BYTES
WARP_LANES = 32  # the lanes of a warp, which a shared access splits into wavefronts before the bank check
SHARED_ALIGNMENT = 16  # bytes, the alignment the memory model gives shared rows (compiler.memory_model)
RING_NAME = "ring"  # the name a staged loop's copy ring gives its shared buffer, which the printer aligns for cp.async


class SwizzleError(ValueError):
    """No row padding within one bank window makes a phase conflict free, so the tile is refused."""


@value
class Shape:
    """The logical extent of a tile and the size of one element: what the program means, not where it lives."""

    rows: int
    cols: int
    elem_bytes: int

    @property
    def row_bytes(self) -> int:
        return self.cols * self.elem_bytes


@value
class Segment:
    """Consecutive bytes of one row that a group of lanes reads in the same phase. Columns are byte offsets."""

    row: int
    byte_col: int
    nbytes: int


@value
class Swizzle:
    """Where a shared word lives. Padding puts each row `row_stride` bytes after the last. An XOR swizzle, CuTe's
    Swizzle<B, M, S>, then flips the `bits` bits from `base` up with the `bits` bits `shift` above them, which permutes
    the words of the tile. The logical strides of a view are untouched: only storage moves."""

    row_stride: int
    bits: int = 0
    base: int = 0
    shift: int = 0

    def __post_init__(self) -> None:
        if self.bits and self.shift < self.bits:
            raise SwizzleError(
                f"an XOR swizzle of {self.bits} bits shifted by {self.shift} reads bits it flips, so it is not a "
                "permutation: the shift must be at least the bit count"
            )

    def word(self, index: int) -> int:
        """The shared word that holds word `index` of the tile."""
        return index ^ (((index >> (self.base + self.shift)) & ((1 << self.bits) - 1)) << self.base)


@value
class SharedLayout:
    """A tile in shared memory: its logical shape and the row stride that places its rows."""

    shape: Shape
    swizzle: Swizzle

    def __post_init__(self) -> None:
        if self.swizzle.row_stride < self.shape.row_bytes:
            raise SwizzleError(
                f"row stride {self.swizzle.row_stride} bytes is shorter than a row of {self.shape.row_bytes} bytes, "
                "so rows would overlap"
            )

    @classmethod
    def infer(
        cls,
        shape: Shape,
        phases: Sequence[Sequence[Segment]],
        alignment: int = SHARED_ALIGNMENT,
        chunk_bytes: int = WORD_BYTES,
    ) -> SharedLayout:
        """The smallest row stride, from the packed row upward, that makes every phase conflict free and keeps rows
        aligned. Strides repeat every bank window, so a window of candidates decides the answer. When no padding does,
        the packed rows take the first XOR swizzle that does, with the fewest bits, then the lowest base and shift. An
        XOR moves whole `chunk_bytes` runs, so a reader of 16-byte chunks (ldmatrix, cp.async) passes 16."""
        for stride in range(shape.row_bytes, shape.row_bytes + WINDOW_BYTES, shape.elem_bytes):
            layout = cls(shape=shape, swizzle=Swizzle(row_stride=stride))
            if stride % alignment == 0 and all(layout.degree(phase) == 1 for phase in phases):
                return layout
        for swizzle in cls._xor_candidates(shape, alignment, chunk_bytes):
            layout = cls(shape=shape, swizzle=swizzle)
            if all(layout.degree(phase) == 1 for phase in phases):
                return layout
        raise SwizzleError(
            f"no row padding under {WINDOW_BYTES} bytes, and no XOR swizzle of the packed rows, makes a "
            f"{shape.rows}x{shape.cols} tile of {shape.elem_bytes}-byte elements conflict free for these phases; read "
            "the tile through a narrower instruction or split it into column blocks"
        )

    @staticmethod
    def _xor_candidates(shape: Shape, alignment: int, chunk_bytes: int) -> Iterator[Swizzle]:
        """The XOR swizzles of the packed rows, fewest bits first. Only a tile whose word count is a power of two has
        them, so that every flipped bit stays inside the tile. The lowest flipped bit is above the chunk's words."""
        words = shape.rows * shape.row_bytes // WORD_BYTES
        if shape.row_bytes % alignment or words & (words - 1):
            return
        address_bits = words.bit_length() - 1
        first_base = (chunk_bytes // WORD_BYTES).bit_length() - 1
        for bits in range(1, address_bits + 1):
            for base in range(first_base, address_bits - bits + 1):
                for shift in range(bits, address_bits - base - bits + 1):
                    yield Swizzle(row_stride=shape.row_bytes, bits=bits, base=base, shift=shift)

    def degree(self, phase: Sequence[Segment]) -> int:
        """The most distinct words one bank serves in a phase: 1 is conflict free, n is an n-way conflict."""
        words = {self.swizzle.word(word) for segment in phase for word in self._words(segment)}
        return max(Counter(word % BANKS for word in words).values(), default=1)

    def _words(self, segment: Segment) -> range:
        if segment.byte_col + segment.nbytes > self.shape.row_bytes:
            raise SwizzleError(
                f"a segment of {segment.nbytes} bytes at byte {segment.byte_col} runs past the "
                f"{self.shape.row_bytes}-byte row, so it would read the next row; split the read at the row end"
            )
        start = segment.row * self.swizzle.row_stride + segment.byte_col
        return range(start // WORD_BYTES, (start + segment.nbytes - 1) // WORD_BYTES + 1)


def row_fragment() -> tuple[tuple[Segment, ...], ...]:
    """The four phases of a 16-row fragment that a warp loads with ldmatrix x4 (fp8 A, and the B tile stored [N][K]).
    Rows 0-7 then 8-15 each read 16 bytes at byte column 0, then at byte column 16. An f32 A fragment reads the same
    16-byte segments, one lane per word, so it has the same phases."""
    return tuple(
        tuple(Segment(row=r + 8 * half, byte_col=16 * column, nbytes=16) for r in range(8))
        for column in (0, 1)
        for half in (0, 1)
    )


def ring_layout(shapes: Sequence[tuple[int, ...]], elem_bytes: int) -> tuple[tuple[int, ...], int]:
    """The element offset of each copy's region within one stage of a copy ring, and the elements one stage takes. A
    region starts on a SHARED_ALIGNMENT boundary, so every cp.async chunk of up to that size lands aligned."""
    per_boundary = SHARED_ALIGNMENT // elem_bytes
    offsets: list[int] = []
    stage = 0
    for shape in shapes:
        offsets.append(stage)
        stage += -(-math.prod(shape) // per_boundary) * per_boundary
    return tuple(offsets), stage


def column_fragment(elem_bytes: int) -> tuple[tuple[Segment, ...], ...]:
    """The two phases in which a warp loads an f32 B fragment stored [K][N]: four k rows, each read as eight
    consecutive n elements. The phase is the same for every n block, so the first block stands for all of them."""
    return tuple(
        tuple(Segment(row=t + 4 * half, byte_col=0, nbytes=8 * elem_bytes) for t in range(4)) for half in (0, 1)
    )
