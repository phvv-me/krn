"""Ragged matmul: C = A @ B through block-shared 8 by 8 tiles, unpadded, since the packed 8-word stride is conflict free

Each block computes one 8 by 8 tile of C. It walks K in steps of 8, stages the A and B tiles of a step in shared memory,
and meets its threads at `block.sync()` before the products are summed. M, N and K are ragged: every staged element
and every output element is guarded at the edge, and an element past the edge stages as zero, so the sums stay exact.
In a step, lane (row, column) of the block reads A's row `row` and B's column `column`. The A reads take one word of a
row, so the lanes of a row group broadcast it, and the B reads take the eight words of one tile row, one per column,
so they hit eight banks. Both tiles are stored at the packed stride of 8 words, which is conflict free for the stores
and the reads alike. The device product must equal NumPy's integer product exactly.

Milestone: 4
Topics: shared memory, tiles, barriers, ragged edges, bank-conflict-free strides
Needs: 550_tiles_transpose_through_shared_memory
"""

import logging

import numpy as np

import krn
from krn import Blocks, Matrix, block, kernel, shared_array, thread
from krn import types as T

log = logging.getLogger("560_tiles_multiply_ragged_matrices_in_shared_tiles")
TILE = 8
THREADS = TILE * TILE


@kernel
def matmul_tile(a: Matrix[T.i32], b: Matrix[T.i32], out: Matrix[T.i32]) -> None:
    a_tile = shared_array(T.i32, 64)
    b_tile = shared_array(T.i32, 64)
    t = thread.index().x
    row = block.index().y * 8 + t // 8
    col = block.index().x * 8 + t % 8
    total = T.i32(0)
    for step in range(-(-a.shape[1] // 8)):
        k = step * 8
        a_value, b_value = T.i32(0), T.i32(0)
        if row < a.shape[0] and k + t % 8 < a.shape[1]:
            a_value = a[row, k + t % 8]
        if k + t // 8 < b.shape[0] and col < b.shape[1]:
            b_value = b[k + t // 8, col]
        a_tile[t // 8 * 8 + t % 8] = a_value
        b_tile[t // 8 * 8 + t % 8] = b_value
        block.sync()
        for i in range(8):
            total += a_tile[t // 8 * 8 + i] * b_tile[i * 8 + t % 8]
        block.sync()
    if row < out.shape[0] and col < out.shape[1]:
        out[row, col] = total


def matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    device = krn.device()
    rows, cols = a.shape[0], b.shape[1]
    out = np.zeros((rows, cols), np.int32)
    matmul_tile[device](a, b, out, launch=Blocks(-(-cols // TILE), -(-rows // TILE), threads=THREADS))
    return out


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"

    a = np.array([[1, 2, 3], [4, 5, 6]], np.int32)
    b = np.array([[1, 0], [0, 1], [1, 1]], np.int32)
    out = matmul(a, b)
    np.testing.assert_array_equal(out, [[4, 5], [10, 11]])
    log.info(
        "%s A=2x3 times B=3x2 (K=3, a partial tile) gives %s, the expected [[4, 5], [10, 11]]", level, out.tolist()
    )

    rng = np.random.default_rng(0)  # seed 0
    a = rng.integers(-50, 50, (19, 13), dtype=np.int32)
    b = rng.integers(-50, 50, (13, 21), dtype=np.int32)
    out = matmul(a, b)
    np.testing.assert_array_equal(out, a @ b)
    log.info("%s 19x13 times 13x21 (seed 0): ragged M, N and K match the numpy product exactly", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
