"""One tile read by two reductions, then by a store: each row is centered on its peak and divided by its sum

`values` is loaded once and read three times: its row maximum and its row sum are reductions over that same tile, and
the stored result reads the tile again, centered on the maximum and divided by the sum. Each block takes one row of
eight columns, so a row of seven leaves one invalid lane, which both reductions ignore. A device keeps each lane's part
of the tile in its registers, while a CPU folds every row on its thread, so the same tile is reduced in both places and
must give the same bits as NumPy's float64 formula, up to the float32 rounding of the stored values.

Milestone: 5
Topics: tiles, row reductions, one tile read by several reductions, invalid lanes, returned arrays
Needs: 515_tiles_write_a_row_softmax
"""

import logging

import numpy as np

import krn
from krn import Matrix, block, empty_like, kernel
from krn import types as T

log = logging.getLogger("514_tiles_reduce_a_register_tile_twice")


@kernel
def center_by_sum(x: Matrix[T.f32]) -> Matrix[T.f32]:
    y = empty_like(x)
    rows, cols = block.tile(1, 8)  # one row per block, and 8 columns cover a row of 7 with one invalid lane
    values = x[rows, cols]
    peak = values.max(axis=1, keepdims=True)
    total = values.sum(axis=1, keepdims=True)
    y[rows, cols] = (values - peak) / total
    return y


def reference(x: np.ndarray) -> np.ndarray:
    v = x.astype(np.float64)
    return (v - v.max(axis=1, keepdims=True)) / v.sum(axis=1, keepdims=True)


def main() -> None:
    level = f"[device {krn.device().target.arch}]"
    rng = np.random.default_rng(0)  # seed 0
    for rows, cols in ((1, 7), (13, 7), (37, 7), (5, 8)):
        x = rng.uniform(0.5, 4.0, (rows, cols)).astype(np.float32)  # positive, so every row sum is positive
        y = center_by_sum(x).numpy()
        np.testing.assert_allclose(y, reference(x), rtol=2**-20, atol=2**-18)
        log.info(
            "%s %d rows of %d columns: each row centered on its peak and divided by its sum, as float64 gives",
            level,
            rows,
            cols,
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
