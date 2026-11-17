"""
A multiply and an add written as separate operations round twice, and `math.fma` rounds once: the two give bits that
differ by one ulp

With a = 1 + 2**-23, b = 1 - 2**-23 and c = -1, the exact product a*b is 1 - 2**-46, so the fused result is -2**-46,
while the product rounded to float32 first is 1 and the sum with c is 0. The strict expression `a * b + c` keeps the two
roundings on every target, so it gives 0.0 on each device, and `math.fma` gives -2**-46 on each device. Storing the
product in its own variable is the same boundary: `p = a * b; s = p + c` also rounds the product first. Not shown: an
accumulator fused into a matrix product, which needs the matrix unit's own contraction rule.

Milestone: 2
Topics: fused multiply-add, contraction, rounding boundaries, strict arithmetic
Needs: 200_numerics_count_bits_and_use_scalar_math
"""

import logging

import numpy as np

import krn
from krn import items, kernel
from krn import math as kmath
from krn import types as T

log = logging.getLogger("247_numerics_fused_and_separate_rounding_at_the_boundary")
A = np.array([1 + 2**-23], np.float32)
B = np.array([1 - 2**-23], np.float32)
C = np.array([-1.0], np.float32)


@kernel
def strict_expression(a: T.vf32, b: T.vf32, c: T.vf32, out: T.vf32) -> None:
    for i in items(a.shape[0]):
        out[i] = a[i] * b[i] + c[i]


@kernel
def stored_product(a: T.vf32, b: T.vf32, c: T.vf32, out: T.vf32) -> None:
    for i in items(a.shape[0]):
        product = a[i] * b[i]
        out[i] = product + c[i]


@kernel
def fused(a: T.vf32, b: T.vf32, c: T.vf32, out: T.vf32) -> None:
    for i in items(a.shape[0]):
        out[i] = kmath.fma(a[i], b[i], c[i])


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    level = f"[device {device.target.arch}]"
    strict = np.zeros(1, np.float32)
    strict_expression[device](A, B, C, strict)
    assert strict[0] == 0.0, f"a * b + c fused: {strict[0]}"
    stored = np.zeros(1, np.float32)
    stored_product[device](A, B, C, stored)
    np.testing.assert_array_equal(stored, strict)
    log.info("%s a * b + c and the stored product both give %s: two roundings", level, strict[0])

    once = np.zeros(1, np.float32)
    fused[device](A, B, C, once)
    np.testing.assert_array_equal(once, np.array([-(2.0**-46)], np.float32))
    log.info("%s math.fma gives -2**-46 = %s: one rounding", level, once[0])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
