"""Shared transpose at two row strides: each block stages an 8 by 8 tile in shared memory, then writes it transposed

Each block loads one 8 by 8 tile of the input into shared memory, meets every other thread at `block.sync()`, and writes
the tile back transposed. The barrier makes the transposed read safe: a thread reads a slot another thread of the block
wrote, so every write must finish before any read starts. Rows and columns past the matrix edge are guarded on the load
and on the store, so a 2 by 3 matrix and a 19 by 13 matrix use one kernel, and the barrier sits outside every guard so
that all 64 threads reach it. `row_words` is the row stride of the tile, a `Const`, so the kernel compiles once for 8
words per row (packed) and once for 12 (padded). A stride changes where the elements sit and never their values, so
both copies must equal NumPy's transpose exactly.

Shared memory has 32 banks of 4-byte words, and a warp's 32 lanes are four groups of eight, one group per tile row. The
store puts lane (group, column) at `group * row_words + column`, and the transposed read takes the eight lanes of one
group down one column of the tile. Packed, the read puts those eight lanes into four banks, two lanes to a bank, a
2-way conflict, while the store is conflict free. Padded to 12 words, the read is conflict free and the store is 2-way,
since two rows of the tile share banks 4 to 7. Padding moves the conflict from the read to the store. `bank_conflicts`
counts both for each stride, and the example asserts the counts.

Milestone: 4
Topics: shared memory, tiles, barriers, bounds, row strides, bank conflicts
Needs: 420_threads_reduce_a_block_through_shared_memory
"""

import logging
from collections import Counter

import numpy as np

import krn
from krn import Blocks, Const, Matrix, block, kernel, shared_array, thread
from krn import types as T

log = logging.getLogger("550_tiles_transpose_through_shared_memory")
PACKED, PADDED = 8, 12  # words per shared row: 32 bytes, and the same row padded to 48 bytes
THREADS = 64


@kernel
def transpose_tile(a: Matrix[T.i32], out: Matrix[T.i32], row_words: Const[int]) -> None:
    # Kernels read no module variables: the tile is 8 rows of a compile-time stride, and 8 is a literal.
    tile = shared_array(T.i32, 8 * row_words)
    t = thread.index().x
    row = block.index().y * 8 + t // 8
    col = block.index().x * 8 + t % 8
    if row < a.shape[0] and col < a.shape[1]:
        tile[t // 8 * row_words + t % 8] = a[row, col]
    block.sync()
    out_row = block.index().x * 8 + t // 8
    out_col = block.index().y * 8 + t % 8
    if out_row < out.shape[0] and out_col < out.shape[1]:
        out[out_row, out_col] = tile[t % 8 * row_words + t // 8]


def transpose(a: np.ndarray, row_words: int) -> np.ndarray:
    device = krn.device()
    rows, cols = a.shape
    out = np.zeros((cols, rows), np.int32)
    transpose_tile[device](a, out, row_words, launch=Blocks(-(-cols // 8), -(-rows // 8), threads=THREADS))
    return out


def bank_conflicts(addresses: list[int]) -> int:
    """The most words of one warp access that share a bank, over 32 banks of 4-byte words."""
    return max(Counter(address % 32 for address in addresses).values())


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"

    lanes = range(32)
    for words, (store, load) in ((PACKED, (1, 2)), (PADDED, (2, 1))):
        measured = (
            bank_conflicts([t // 8 * words + t % 8 for t in lanes]),
            bank_conflicts([t % 8 * words + t // 8 for t in lanes]),
        )
        assert measured == (store, load), (words, measured)
        log.info("%s %d-word rows: the tile store is %d-way, the transposed read %d-way", level, words, store, load)

    a = np.array([[0, 1, 2], [3, 4, 5]], np.int32)
    for words in (PACKED, PADDED):
        np.testing.assert_array_equal(transpose(a, words), [[0, 3], [1, 4], [2, 5]])
    log.info("%s 2x3 input through packed and padded tiles with ragged edges: %s", level, a.T.tolist())

    rng = np.random.default_rng(0)  # seed 0
    a = rng.integers(-1000, 1000, (19, 13), dtype=np.int32)
    for words in (PACKED, PADDED):
        np.testing.assert_array_equal(transpose(a, words), a.T)
    log.info("%s 19x13 input through packed and padded tiles match numpy transpose exactly", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
