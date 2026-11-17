"""Loop over a tensor: `items(x)` counts each axis of `x`, so `for i, j in items(x)` visits every element of a matrix

A thread's items are the elements of the array it loops over. `items(x)` takes the array itself, as `items(x.shape[0])`
and `items(x.shape[0], x.shape[1])` take its counts, so the loop names one index per axis of `x`. The vector and matrix
kernels below are the same loop at rank 1 and rank 2, and the matrix count is ragged in both axes.

Milestone: 1
Topics: loops over an array, items, ragged extents, ranks
Needs: 105_language_write_elementwise_array_kernels
"""

import logging

import numpy as np

import krn
from krn import items, kernel
from krn import types as T

log = logging.getLogger("195_language_loop_over_a_tensor")


@kernel
def double(x: T.vf32, out: T.vf32) -> None:
    for i in items(x):
        out[i] = x[i] * 2.0


@kernel
def double_matrix(x: T.mf32, out: T.mf32) -> None:
    for i, j in items(x):
        out[i, j] = x[i, j] * 2.0


def main() -> None:
    level = f"[device {krn.device().target.arch}]"
    rng = np.random.default_rng(195)
    v = rng.standard_normal(1003).astype(np.float32)
    out = np.zeros_like(v)
    double(v, out)
    np.testing.assert_array_equal(out, v * np.float32(2))
    log.info("%s items(x) on a vector of %d matches numpy", level, v.size)

    m = rng.standard_normal((37, 19)).astype(np.float32)
    out_m = np.zeros_like(m)
    double_matrix(m, out_m)
    np.testing.assert_array_equal(out_m, m * np.float32(2))
    log.info("%s for i, j in items(x) on a 37 by 19 matrix matches numpy", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
