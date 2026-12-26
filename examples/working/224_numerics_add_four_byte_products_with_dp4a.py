"""Four byte products added to a word by `math.dp4a`, on every device

`math.dp4a(a, b, c)` reads `a` and `b` as four signed bytes each, multiplies them lane by lane and adds the four
products to `c`, wrapped to 32 bits. It is the step of an int8 matrix product. An NVIDIA card has one instruction for
it, and other devices compute four byte products, with the same bits. The Apple GPU says so with a PerformanceWarning,
which is expected.

Milestone: 4
Topics: int8 products, dp4a, wrapping integers, targets
Needs: 200_numerics_count_bits_and_use_scalar_math
"""

import logging

import numpy as np

import krn
from krn import T, items, kernel, math

log = logging.getLogger("224_numerics_add_four_byte_products_with_dp4a")
SEED = 0


@kernel
def dot4(a: T.vi32, b: T.vi32, c: T.vi32, out: T.vi32) -> None:
    for i in items(a):
        out[i] = math.dp4a(a[i], b[i], c[i])


def expected(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """`c` plus the four signed byte products of `a` and `b`, wrapped to a signed 32-bit word."""
    products = a.view(np.int8).reshape(-1, 4).astype(np.int64) * b.view(np.int8).reshape(-1, 4)
    return (c + products.sum(axis=1)).astype(np.int32)


def main() -> None:
    rng = np.random.default_rng(SEED)
    a, b, c = rng.integers(-(2**31), 2**31, (3, 300), dtype=np.int32)
    a[:3] = b[:3] = 0x7F7F7F7F, -1, -(2**31)
    c[0] = 2**31 - 1
    for device in krn.devices():
        with device:
            out = np.zeros_like(a)
            dot4(a, b, c, out)
            np.testing.assert_array_equal(out, expected(a, b, c), device.target.arch)
            log.info("[device %s] dp4a of %d words is the sum of their byte products", device.target.arch, a.size)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
