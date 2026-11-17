"""Dropout from Philox: an element keeps or drops by the first word of its own block, and the kept ones scale by 1/(1-p)

Dropout needs one random number per element, and a counter-based generator gives it without state: the block of an
element is its index, under the seed as key, so the mask is the same on every run and on every device, and any element
can be recomputed on its own. The kernel draws word 0 of each element's block on 32 by 32 tiles of a ragged 100 by 70
matrix, keeps the element when the word is below (1 - p) times 2**32, and scales it by 1/(1 - p) in float32. Every kept
element and every dropped element equals a Python-integer oracle, so the mask is checked bit for bit, not in rate.

Milestone: 4
Topics: dropout, counter-based random numbers, per-element masks, tiles, ragged edges
Needs: 470_threads_draw_philox_words_on_tiles
"""

import logging

import numpy as np

import krn
from krn import Matrix, block, kernel, rng
from krn import types as T

log = logging.getLogger("475_threads_drop_elements_with_philox")
ROWS, COLS = 100, 70
SEED = 2026
P = 0.25  # the drop probability, exact in binary so the keep threshold is exact
MASK = 0xFFFFFFFF


@kernel
def dropout_tiles(
    x: Matrix[T.f32], index: Matrix[T.u32], seed: T.u32, keep_below: T.u32, keep: T.f32, y: Matrix[T.f32]
) -> None:
    rows, cols = block.tile(32, 32)
    y[rows, cols] = rng.dropout(x[rows, cols], index[rows, cols], seed, keep_below, keep)


def oracle_word0(counter: int, seed: int) -> int:
    """Word 0 of the Philox-4x32-10 block of `counter` under `seed`, from the round definition over Python integers."""
    c, k = [counter, 0, 0, 0], [seed, 0]
    for round_index in range(10):
        if round_index:
            k = [(k[0] + 0x9E3779B9) & MASK, (k[1] + 0xBB67AE85) & MASK]
        p0, p1 = 0xD2511F53 * c[0], 0xCD9E8D57 * c[2]
        c = [((p1 >> 32) ^ c[1] ^ k[0]) & MASK, p1 & MASK, ((p0 >> 32) ^ c[3] ^ k[1]) & MASK, p0 & MASK]
    return c[0]


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng_host = np.random.default_rng(SEED)
    x = rng_host.standard_normal((ROWS, COLS)).astype(np.float32)
    assert np.all(np.abs(x) >= np.finfo(np.float32).tiny), "Apple flushes subnormals, so the inputs must be normal"
    index = np.arange(ROWS * COLS, dtype=np.uint32).reshape(ROWS, COLS)
    keep_below = np.uint32(round((1 - P) * 2**32))
    keep = np.float32(1 - P)
    y = np.zeros((ROWS, COLS), np.float32)
    dropout_tiles[device](x, index, np.uint32(SEED), keep_below, keep, y)

    want = np.zeros((ROWS, COLS), np.float32)
    kept = 0
    for r in range(ROWS):
        for c in range(COLS):
            if oracle_word0(int(index[r, c]), SEED) < int(keep_below):
                want[r, c] = x[r, c] / keep
                kept += 1
    np.testing.assert_array_equal(y, want)
    log.info(
        "%s dropout of %d x %d at p=%.2f: %d elements kept, all %d masks and scaled values equal the oracle",
        level,
        ROWS,
        COLS,
        P,
        kept,
        ROWS * COLS,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
