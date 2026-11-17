"""Row softmax: each block takes one row as a tile, shifts it by its maximum, exponentiates it and divides by its sum

`rows, cols = block.tile(1, 8)` gives each block one row and eight columns, so a row of seven leaves one invalid lane,
which the maximum and the sum ignore. The shift by the row maximum keeps every exponential at most one, so a common
offset of a thousand changes nothing. The sum accumulates in float32, the default for a float of 32 bits or fewer. `y`
is the array the kernel returns, sized like `x`, and the exponential is the accurate one, not the fast approximation of
the tutorials. The results are checked against NumPy's float64 softmax.

Milestone: 5
Topics: tiles, row reductions, numerical stability, invalid lanes, returned arrays
Needs: 520_tiles_softmax_rows_longer_than_a_tile
"""

import logging

import numpy as np

import krn
from krn import Matrix, block, empty_like, kernel
from krn import types as T

log = logging.getLogger("515_tiles_write_a_row_softmax")


@kernel
def softmax_rows(x: Matrix[T.f32]) -> Matrix[T.f32]:
    y = empty_like(x)
    rows, cols = block.tile(1, 8)  # one row per block, and 8 columns cover a row of 7 with one invalid lane
    values = x[rows, cols]
    weights = (values - values.max(keepdims=True)).exp()
    y[rows, cols] = weights / weights.sum(axis=1, keepdims=True)
    return y


def reference(x: np.ndarray) -> np.ndarray:
    v = x.astype(np.float64)
    e = np.exp(v - v.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def main() -> None:
    level = f"[device {krn.device().target.arch}]"

    tiny = np.array([[0, 0, 0], [1000, 1000, 1000]], np.float32)
    y = softmax_rows(tiny).numpy()
    np.testing.assert_allclose(y, np.full((2, 3), 1 / 3), rtol=2**-22)
    np.testing.assert_allclose(y.sum(axis=1), 1, rtol=2**-22)
    log.info("%s rows [[0, 0, 0], [1000, 1000, 1000]]: every probability is %.6f", level, y[0, 0])

    rng = np.random.default_rng(0)
    ragged = (rng.standard_normal((37, 7)) * 3 - 5).astype(np.float32)  # negative values, 7 columns
    ragged = ragged + np.float32(4096)  # a large common shift changes no probability
    y = softmax_rows(ragged).numpy()
    np.testing.assert_allclose(y, reference(ragged), rtol=2**-22, atol=2**-30)
    log.info("%s softmax of %d rows of %d columns agrees with the float64 reference", level, *ragged.shape)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
