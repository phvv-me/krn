"""Read packed integers: an `int4` or `uint4` array is stored two elements to a byte, and `x[i]` reads one element as
its byte type, so `x[i].to(T.f32)` widens it as any integer widens.

A host array of ml_dtypes int4 is copied packed, low element first in each byte, so an odd length takes a half byte at
the end. The vector and matrix kernels read every element by index and never store into the packed array: a store, a
tile or an atomic update of packed elements is refused by name.

Milestone: 1
Topics: sub-byte integers, packed storage, element loads, widening
Needs: 195_language_loop_over_a_tensor
"""

import logging

import ml_dtypes
import numpy as np

import krn
from krn import items, kernel
from krn import types as T

log = logging.getLogger("197_language_read_packed_int4")


@kernel
def widen(x: T.vi4, out: T.vf32) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i].to(T.f32)


@kernel
def widen_matrix(x: T.mu4, out: T.mf32) -> None:
    for i, j in items(x):
        out[i, j] = x[i, j].to(T.f32)


def main() -> None:
    level = f"[device {krn.device().target.arch}]"
    rng = np.random.default_rng(197)
    v = rng.integers(-8, 8, size=1001).astype(ml_dtypes.int4)
    out = np.zeros(v.shape, np.float32)
    widen(v, out)
    np.testing.assert_array_equal(out.astype(np.float64), v.astype(np.float64))
    log.info("%s an odd-length int4 vector of %d widens to float32 exactly", level, v.size)

    m = rng.integers(0, 16, size=(37, 19)).astype(ml_dtypes.uint4)
    out_m = np.zeros(m.shape, np.float32)
    widen_matrix(m, out_m)
    np.testing.assert_array_equal(out_m.astype(np.float64), m.astype(np.float64))
    log.info("%s a 37 by 19 uint4 matrix widens to float32 exactly", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
