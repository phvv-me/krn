"""Find where each row of a tile holds its largest and its smallest element, with ties and NaN settled by one rule

`tile.argmax(axis=1, keepdims=True)` returns the position of a row's largest element: the lowest position when several
hold it, and the first NaN when the row has one, since a NaN ranks above every number. `argmin` follows the same rule
for the smallest. The rows below plant a tie at the maximum, a tie at the minimum, two NaN and a row of equal values.
Each device position must equal NumPy's argmax and argmin exactly, because a position is an integer and no rounding
enters it.

Milestone: 4
Topics: tile reductions, argmax, argmin, ties, NaN ordering
Needs: 500_tiles_pool_blocks_with_max_and_mean
"""

import logging

import numpy as np

import krn
from krn import Matrix, Tiles, block, kernel
from krn import types as T

log = logging.getLogger("446_threads_argmax_ties_and_nan")


@kernel
def row_extrema(x: Matrix[T.f32], high: Matrix[T.i32], low: Matrix[T.i32]) -> None:
    rows, cols = block.tile(8, 64)
    high[rows, 0:1] = x[rows, cols].argmax(axis=1, keepdims=True)
    low[rows, 0:1] = x[rows, cols].argmin(axis=1, keepdims=True)


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"

    x = np.random.default_rng(7).uniform(-3, 3, (16, 64)).astype(np.float32)  # seed 7; two blocks of 8 rows
    x[0, [10, 50]] = 9.0  # a tie at the maximum: position 10
    x[1, [30, 2]] = np.nan  # two NaN: the first, position 2, is the answer for both argmax and argmin
    x[2] = 1.5  # every lane ties: position 0
    x[3, [7, 40]] = -9.0  # a tie at the minimum: position 7
    high, low = np.zeros((16, 1), np.int32), np.zeros((16, 1), np.int32)
    row_extrema[device](x, high, low, launch=Tiles(x.shape, (8, 64)))

    np.testing.assert_array_equal(high.ravel(), np.argmax(x, axis=1))
    np.testing.assert_array_equal(low.ravel(), np.argmin(x, axis=1))
    log.info("%s largest positions %s", level, high.ravel().tolist())
    log.info("%s smallest positions %s", level, low.ravel().tolist())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
