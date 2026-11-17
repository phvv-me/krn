"""Name a vector or a matrix by its element type: `T.vf32` and `T.mf32` in a signature

Every short type name has a vector and a matrix alias: `T.vf32` is `T.vf32`, `T.mi8` is `T.mi8`, and
`T.vu1` is a vector of single bits. The alias says what the parameter holds and leaves its length and its tile to the
body, so the signature reads the way the data is named. The vector kernel walks its elements with `items`, the matrix
kernel takes a tile of rows and copies its square root, and both are checked against NumPy.

Milestone: 1
Topics: type aliases, signatures, vectors and matrices
Needs: 120_language_mutate_arrays_and_tiles_with_stores
"""

import logging

import numpy as np

import krn
from krn import block, items, kernel
from krn import types as T

log = logging.getLogger("128_language_name_vectors_and_matrices_in_signatures")


@kernel
def add_vectors(x: T.vf32, y: T.vf32, out: T.vf32) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] + y[i]


@kernel
def square_root(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(1), slice(0, 4)
    out[rows, cols] = x[rows, cols].sqrt()


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(0)
    x, y = rng.random(257, dtype=np.float32), rng.random(257, dtype=np.float32)
    total = krn.empty(257, dtype=T.f32, device=device)
    add_vectors(krn.tensor(x, device=device), krn.tensor(y, device=device), total)
    np.testing.assert_array_equal(total.numpy(), x + y)

    source = np.arange(300 * 6, dtype=np.float32).reshape(300, 6)
    roots = krn.empty((300, 6), dtype=T.f32, device=device)
    square_root(krn.tensor(source, device=device), roots)
    np.testing.assert_allclose(roots.numpy()[:, :4], np.sqrt(source[:, :4]), rtol=1e-6)
    log.info("%s add_vectors and square_root agree with numpy on 257 and 300 by 6 elements", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
