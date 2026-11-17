"""`math.max` and `math.min` are the builtins: n-ary, with the same names in the kernel

In a kernel, `max(a, b, c)` and `math.max(a, b, c)` are one operation, and so are `min` and `math.min`. Each takes two
or more operands and folds them left, and a float NaN propagates whatever the order of the operands, as numpy.maximum
does. Integer operands compare exactly. A clamp is `min(max(x, lo), hi)`, which equals numpy.clip for lo <= hi.

Milestone: 2
Topics: math.max, math.min, builtins, n-ary folds, NaN propagation
Needs: 100_language_write_saxpy_in_the_simt_style
"""

import logging

import numpy as np

import krn
from krn import empty_like, items, kernel, math
from krn import types as T

log = logging.getLogger("203_numerics_math_max_and_min_match_the_builtins")


@kernel
def clamp_with_builtins(x: T.vf32, lo: T.vf32, hi: T.vf32) -> T.vf32:
    """The builtins: a clamp of each lane between its two bounds."""
    out = empty_like(x)
    for i in items(x.shape[0]):
        out[i] = min(max(x[i], lo[i]), hi[i])
    return out


@kernel
def clamp_with_math(x: T.vf32, lo: T.vf32, hi: T.vf32) -> T.vf32:
    """`krn.math` spells the same clamp: `math.max` and `math.min` take any number of operands."""
    out = empty_like(x)
    for i in items(x.shape[0]):
        out[i] = math.min(math.max(x[i], lo[i]), hi[i])
    return out


@kernel
def largest_of_three(a: T.vu8, b: T.vu8, c: T.vu8) -> T.vu8:
    """Integer lanes fold n-ary too: the largest of three bytes, with the builtin."""
    out = empty_like(a)
    for i in items(a.shape[0]):
        out[i] = max(a[i], b[i], c[i])
    return out


@kernel
def smallest_of_three(a: T.vf32, b: T.vf32, c: T.vf32) -> T.vf32:
    """The same fold on floats: `math.min` of three, with a NaN in any operand propagating."""
    out = empty_like(a)
    for i in items(a.shape[0]):
        out[i] = math.min(a[i], b[i], c[i])
    return out


def main() -> None:
    level = f"[device {krn.device().target.arch}]"
    rng = np.random.default_rng(203)
    x = (rng.standard_normal(2000) * 3).astype(np.float32)
    lo = (x - rng.uniform(0.0, 2.0, x.size)).astype(np.float32)
    hi = (x + rng.uniform(0.0, 2.0, x.size)).astype(np.float32)
    want = np.clip(x, lo, hi)
    np.testing.assert_array_equal(clamp_with_builtins(x, lo, hi).numpy(), want)
    np.testing.assert_array_equal(clamp_with_math(x, lo, hi).numpy(), want)
    log.info("%s min(max(x, lo), hi) and math.min(math.max(...)) equal numpy.clip on %d lanes", level, x.size)

    a, b, c = (rng.integers(0, 256, 500, dtype=np.uint8) for _ in range(3))
    np.testing.assert_array_equal(largest_of_three(a, b, c).numpy(), np.maximum(np.maximum(a, b), c))
    log.info("%s the builtin max of three bytes equals numpy's, lane by lane", level)

    p, q, r = (rng.standard_normal(500).astype(np.float32) for _ in range(3))
    p[7] = np.nan
    np.testing.assert_array_equal(smallest_of_three(p, q, r).numpy(), np.minimum(np.minimum(p, q), r))
    assert np.isnan(smallest_of_three(p, q, r).numpy()[7])
    log.info("%s math.min of three floats propagates the NaN and equals numpy.minimum", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
