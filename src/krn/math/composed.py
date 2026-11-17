"""Composed software routes of strict float functions, for the targets whose hardware has no native instruction of them.

Each route is plain krn code over the float operations every target has: add, subtract, multiply, divide, comparisons
and conditional expressions, with no bit access and no fused multiply-add. The product of two floats is split exactly by
Dekker's method and each sum is tested exactly by an error-free expansion, so each route is correctly rounded wherever
the float arithmetic is IEEE. This module imports nothing from `krn.math`: the operations there bind these routes.
"""

from krn.frontend.kernel import kernel
from krn.types.numbers.floating import fp


@kernel
def _sign_carrier[F: fp](a: F, b: F, c: F) -> F:
    """A float with the sign of the exact sum a + b + c, and zero exactly when the sum is zero.

    The three values are summed into a nonoverlapping expansion (Shewchuk's grow-expansion), whose largest component
    carries the sign of the exact sum."""
    total = a + b
    bb = total - a
    low = (a - (total - bb)) + (b - bb)
    partial = c + low
    bb = partial - c
    dropped = (c - (partial - bb)) + (low - bb)
    partial_total = partial + total
    bb = partial_total - partial
    dropped_total = (partial - (partial_total - bb)) + (total - bb)
    return partial_total if partial_total != 0.0 else dropped_total if dropped_total != 0.0 else dropped


@kernel
def _sqrt_candidate[F: fp](m: F) -> F:
    """The correctly rounded square root of m in [1, 4), whose root lies in [1, 2).

    Newton's iteration brings a start within a few spacings of the root. Each round then moves the candidate by one
    spacing u when the midpoint between it and its neighbour lies on the other side of the root, which is decided
    exactly. With s the candidate and R = m - s * s, the root is above the upper midpoint exactly when R - s * u > 0,
    and below the lower midpoint exactly when R + s * u <= 0, since both quantities are multiples of 2**-46 and the
    midpoints' own term u * u / 4 = 2**-48 is then decided by the sign of R alone."""
    s = 0.5 * m + 0.5
    s = 0.5 * (s + m / s)
    s = 0.5 * (s + m / s)
    s = 0.5 * (s + m / s)
    s = 0.5 * (s + m / s)
    for _ in range(3):
        split = 4097.0 * s  # 2**12 + 1, Veltkamp's splitting constant for a 24-bit significand
        high = split - (split - s)
        low = s - high
        square = s * s
        square_error = ((high * high - square) + 2.0 * high * low) + low * low
        residual = m - square  # exact: m and the square agree to a factor of two, by Sterbenz
        spacing = s * 1.1920928955078125e-07  # 2**-23, the spacing of the candidates
        up = _sign_carrier(residual, -square_error, -spacing) > 0.0
        down = _sign_carrier(residual, -square_error, spacing) <= 0.0
        s = s + 1.1920928955078125e-07 if up else s - 1.1920928955078125e-07 if down else s
    return s


@kernel
def sqrt_composed[F: fp](x: F) -> F:
    """The square root of x, correctly rounded, as a composition of the candidate above.

    A positive finite x is scaled by powers of four into [1, 4) with an exact power-of-two factor, so the candidate
    decides the result for every binade: sqrt(x) = sqrt(m) * 2**k exactly. A negative x returns NaN, zero, infinity
    and NaN return themselves. The float operations of a flushing target read a subnormal x as zero, as its native
    square root does. Measured while the CPU still used this route: exhaustive over all 2**32 float32 patterns on the
    CPU host with subnormals compared (no flush); on apple_m4 exhaustive over zero and normal inputs only, because
    Apple flushes the subnormal lanes. The CPU host now prints the native root, which gives the same bits (see the
    handoff)."""
    small = x < 5.421010862427522e-20  # 2**-64
    t = x * 1.8446744073709552e19 if small else x  # 2**64
    one = x * 0.0 + 1.0  # a float of x's type, which the factors below take
    r = one * 2.3283064365386963e-10 if small else one  # 2**-32
    small = t < 5.421010862427522e-20
    t = t * 1.8446744073709552e19 if small else t
    r = r * 2.3283064365386963e-10 if small else r
    small = t < 1.0
    t = t * 1.8446744073709552e19 if small else t
    r = r * 2.3283064365386963e-10 if small else r
    p2 = one
    m = t
    big = m >= 1.8446744073709552e19  # 4**32
    m = m * 5.421010862427522e-20 if big else m
    p2 = p2 * 4294967296.0 if big else p2
    big = m >= 4294967296.0  # 4**16
    m = m * 2.3283064365386963e-10 if big else m
    p2 = p2 * 65536.0 if big else p2
    big = m >= 65536.0  # 4**8
    m = m * 1.52587890625e-05 if big else m
    p2 = p2 * 256.0 if big else p2
    big = m >= 256.0  # 4**4
    m = m * 0.00390625 if big else m
    p2 = p2 * 16.0 if big else p2
    big = m >= 16.0  # 4**2
    m = m * 0.0625 if big else m
    p2 = p2 * 4.0 if big else p2
    big = m >= 4.0  # 4**1
    m = m * 0.25 if big else m
    p2 = p2 * 2.0 if big else p2
    root = _sqrt_candidate(m) * p2 * r
    finite = x <= 3.4028234663852886e38
    return root if x > 0.0 and finite else x if x >= 0.0 or x != x else (x - x) / (x - x)
