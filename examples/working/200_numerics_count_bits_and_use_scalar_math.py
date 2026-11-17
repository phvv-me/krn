"""Integer bit tricks, scalar math and the integer and fused-multiply-add contracts a kernel relies on

The bit functions (`math.popc`, `math.brev`, `math.clz`, `math.ffs`) take any fixed-width integer, and the
right instruction follows from its width, so a 32-bit and a 64-bit popcount each get their own instruction. Each
result is checked against Python integers, which share no code with the kernel, and the 600 inputs include 0, 1 and
2**31, so the block edge is crossed. `cbrt`, `log10`, `trunc` and `fma` each write their own output and are checked
against float64 NumPy within a stated tolerance. `fma` rounds once: for (1 + 2**-12)**2 - (1 + 2**-11) it returns
2**-24, where a product rounded before the sum returns 0. Integer arithmetic wraps, and `checked_add` is the form that
raises on overflow.

Milestone: 1
Topics: integer types, bit intrinsics, scalar math, fused multiply-add, wrapping arithmetic
Needs: 100_language_write_saxpy_in_the_simt_style
"""

import logging

import numpy as np

import krn
from krn import items, kernel, math
from krn import types as T

log = logging.getLogger("200_numerics_count_bits_and_use_scalar_math")


@kernel
def bit_tricks(x: T.vu32, ones: T.vu32, flipped: T.vu32, zeros: T.vu32, low: T.vu32) -> None:
    for i in items(x.shape[0]):
        ones[i] = math.popc(x[i])
        flipped[i] = math.brev(x[i])
        zeros[i] = math.clz(x[i])
        low[i] = math.ffs(x[i])


@kernel
def popcount64(x: T.vu64, ones: T.vu32) -> None:
    for i in items(x.shape[0]):
        ones[i] = math.popc(x[i])


@kernel
def scalar_helpers(x: T.vf32, roots: T.vf32, logs: T.vf32, whole: T.vf32, affine: T.vf32) -> None:
    for i in items(x.shape[0]):
        roots[i] = math.cbrt(x[i])
        logs[i] = math.log10(x[i])
        whole[i] = math.trunc(x[i])
        affine[i] = math.fma(x[i], 2.0, 1.0)


@kernel
def fused(a: T.vf32, b: T.vf32, c: T.vf32, out: T.vf32) -> None:
    for i in items(a.shape[0]):
        out[i] = math.fma(a[i], b[i], c[i])


@kernel
def rounded_product(a: T.vf32, b: T.vf32, c: T.vf32, out: T.vf32) -> None:
    for i in items(a.shape[0]):
        out[i] = a[i] * b[i] + c[i]  # strict arithmetic rounds the product before the sum


@kernel
def wrapped_sum(a: T.vu32, b: T.vu32, out: T.vu32) -> None:
    for i in items(a.shape[0]):
        out[i] = a[i] + b[i]


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(9)

    x = np.concatenate([rng.integers(0, 1 << 32, 597, dtype=np.uint32), [0, 1, 1 << 31]]).astype(np.uint32)
    outputs = [np.zeros(x.size, np.uint32) for _ in range(4)]
    bit_tricks[device](x, *outputs)
    values = [int(v) for v in x]
    oracle = [
        [v.bit_count() for v in values],
        [int(f"{v:032b}"[::-1], 2) for v in values],
        [32 - v.bit_length() for v in values],
        [(v & -v).bit_length() for v in values],
    ]
    for name, got, want in zip(("popc", "brev", "clz", "ffs"), outputs, oracle, strict=True):
        np.testing.assert_array_equal(got, want, err_msg=name)
        log.info("%s %-14s matches Python on %d integers", level, name, x.size)

    wide = np.concatenate(
        [rng.integers(0, np.iinfo(np.uint64).max, 597, dtype=np.uint64, endpoint=True), [0, 1, 1 << 63]]
    ).astype(np.uint64)
    ones64 = np.zeros(wide.size, np.uint32)
    popcount64[device](wide, ones64)
    np.testing.assert_array_equal(ones64, [int(v).bit_count() for v in wide])
    log.info("%s %-14s matches Python on %d 64-bit integers", level, "popcount", wide.size)

    y = rng.uniform(0.1, 50, 400).astype(np.float32)
    roots, logs = np.zeros_like(y), np.zeros_like(y)
    whole, affine = np.zeros_like(y), np.zeros_like(y)
    scalar_helpers[device](y, roots, logs, whole, affine)
    f = y.astype(np.float64)
    np.testing.assert_allclose(roots, np.cbrt(f), rtol=2**-21, atol=0)
    np.testing.assert_allclose(logs, np.log10(f), rtol=2**-21, atol=2**-21)
    np.testing.assert_array_equal(whole, np.trunc(f))
    np.testing.assert_allclose(affine, 2 * f + 1, rtol=2**-23, atol=0)
    log.info("%s cbrt, log10, trunc and fma(x, 2, 1) each agree with float64 numpy on %d values", level, y.size)

    a = np.full(300, 1 + 2**-12, np.float32)
    c = np.full(300, -(1 + 2**-11), np.float32)
    product, rounded = np.zeros(300, np.float32), np.zeros(300, np.float32)
    fused[device](a, a, c, product)
    rounded_product[device](a, a, c, rounded)
    assert np.all(product == 2.0**-24), product[:3]
    assert np.all(rounded == 0.0), rounded[:3]
    log.info("%s fma((1+2^-12)^2 - (1+2^-11)) = 2^-24; the product rounded first gives 0", level)

    u = np.tile(np.array([0xFFFFFFFF, 7], np.uint32), 150)
    total = np.zeros(300, np.uint32)
    wrapped_sum[device](u, np.tile(np.array([2, 5], np.uint32), 150), total)
    np.testing.assert_array_equal(total, np.tile([1, 12], 150))
    log.info("%s 0xFFFFFFFF + 2 = 1 and wraps on every lane", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
