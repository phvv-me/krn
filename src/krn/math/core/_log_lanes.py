from ... import math
from ...frontend.kernel import kernel
from ...types.numbers.floating import f32
from ...types.numbers.integer import i32


@kernel
def _log_lanes[F: f32](x: F) -> f32:
    """The natural logarithm in f32 with no call and no branch, so a loop over it runs in SIMD lanes; within 0.77
    places of f32.

    x is 2**e (1 + m) with 1 + m in [sqrt(1/2), sqrt(2)), read from its bits, a subnormal x after a scaling by 2**23.
    log(1 + m) is m - m**2 / 2 + m**3 times a minimax polynomial of degree 8 (the coefficients of Cephes' `logf`), and
    e ln 2 is added in 2 parts. Zero gives minus infinity, plus infinity itself, and a value below zero or a NaN a
    NaN."""
    tiny = x < 1.1754943508222875e-38
    bits = math.bitcast(math.where(tiny, x * 8388608.0, x), i32)
    part = math.bitcast((bits & 0x007FFFFF) | 0x3F800000, f32)
    big = part > 1.4142135623730951
    m = math.where(big, part * 0.5, part) - 1.0
    e = (((bits >> 23) & 0xFF) - math.where(tiny, 150, 127) + math.where(big, 1, 0)).to(f32)
    high = math.fma(m, 7.0376836292e-2, -1.1514610310e-1, m, 1.1676998740e-1, m, -1.2420140846e-1)
    middle = math.fma(high, m, 1.4249322787e-1, m, -1.6668057665e-1, m, 2.0000714765e-1)
    series = math.fma(middle, m, -2.4999993993e-1, m, 3.3333331174e-1) * m * m * m
    found = math.fma(e, 0.693359375, m + (math.fma(e, -2.12194440e-4, series) - 0.5 * m * m))
    return _log_edges(x, found)


@kernel
def _log_edges[F: f32](x: F, found: F) -> f32:
    """`found` for a finite x above zero, and the limit elsewhere: minus infinity at zero, x itself at plus infinity,
    a NaN below zero and for a NaN."""
    above = math.where(x > 3.4028234663852886e38, x, found)
    return math.where(x > 0.0, above, math.where(x == 0.0, -math.inf, math.nan))
