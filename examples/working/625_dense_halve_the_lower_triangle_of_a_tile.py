"""Halve the diagonal of a tile: `tril_half_diagonal` is the Phi operator of the Cholesky adjoint, one tile operation

`krn.linalg.tril_half_diagonal` keeps the lower triangle of a tile and halves its diagonal, so the result is
`np.tril(a, -1)` plus half of the diagonal, and the strict upper triangle is zero. It is built from two masks, the row
and column indices as `arange` tiles compared with `where`, so one body covers every size: the sizes here are 1, 5, 7
and 13, and the 7 by 7 and 13 by 13 tiles are not powers of two. The Cholesky factor and the triangular solve of the
same package are not built: each must refuse a non-positive pivot by name, which no tile operation can do yet, so they
are a planned item in examples/planned.

Milestone: 6
Topics: dense tiles, triangular masks, the Phi operator, tile helpers
Needs: 515_tiles_write_a_row_softmax
"""

import logging

import numpy as np

import krn
from krn import Const, Matrix, block, empty_like, kernel
from krn import types as T
from krn.linalg import tril_half_diagonal

log = logging.getLogger("625_dense_halve_the_lower_triangle_of_a_tile")


@kernel
def halve_lower(a: Matrix[T.f32], size: Const[int]) -> Matrix[T.f32]:
    y = empty_like(a)
    rows, cols = block.tile(size, size)
    y[rows, cols] = tril_half_diagonal(a[rows, cols])
    return y


def reference(a: np.ndarray) -> np.ndarray:
    return np.tril(a, -1) + 0.5 * np.diag(np.diag(a))


def main() -> None:
    level = f"[device {krn.device().target.arch}]"
    rng = np.random.default_rng(0)  # seed 0
    for n in (1, 5, 7, 13):
        a = rng.standard_normal((n, n)).astype(np.float32)
        y = halve_lower(a, n).numpy()
        np.testing.assert_array_equal(y, reference(a))
        log.info("%s %dx%d tile: the lower triangle with its diagonal halved matches numpy exactly", level, n, n)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
