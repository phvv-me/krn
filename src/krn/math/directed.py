"""Directed rounding of float32 sums, products, quotients and roots (CONTRIBUTING rule 7, M1-ADD-14): the result rounded
to nearest, moved one spacing toward the mode when its exact residual has the wrong sign. Plain krn code over the float
operations every target has, so the composed route runs wherever no native row does (NVIDIA prints its rounded rows).

The spacing of the float32 grid at a positive m comes from the power-of-two factor found by scaling m into [1, 2): the
spacing above m is 2**(e - 23) for m = 2**e * r, and the spacing below is half of it when m is a power of two above the
smallest normal. A target that flushes subnormals (Apple) reads a spacing or a residual below 2**-126 as zero, so the
operands are scaled by powers of two first: the residual and the spacing of the scaled result stay normal, and the
stepped result is scaled back by the same power of two, exactly. The open range is a nonzero result below 2**-126
(below 2**-100 for the fused product, whose residuals go subnormal sooner); it is not handled yet on any target, so no
lane there is claimed exact.
"""

from krn import math
from krn.frontend.kernel import kernel
from krn.math.core.sqrt_composed import _sign_carrier
from krn.types.numbers.floating import fp


@kernel
def _significand[F: fp](m: F) -> F:
    """r in [1, 2) with m = r * 2**e, for a positive finite m. A subnormal m is scaled up first, which is exact."""
    t = m * 1.8446744073709552e19 if m < 5.421010862427522e-20 else m  # 2**64 below 2**-64
    t = t * 1.8446744073709552e19 if t < 5.421010862427522e-20 else t
    t = t * 1.8446744073709552e19 if t < 1.0 else t
    t = t * 5.421010862427522e-20 if t >= 1.8446744073709552e19 else t
    t = t * 2.3283064365386963e-10 if t >= 4294967296.0 else t
    t = t * 1.52587890625e-05 if t >= 65536.0 else t
    t = t * 0.00390625 if t >= 256.0 else t
    t = t * 0.0625 if t >= 16.0 else t
    t = t * 0.25 if t >= 4.0 else t
    t = t * 0.5 if t >= 2.0 else t
    return t


@kernel
def _spacing_above[F: fp](m: F) -> F:
    """The spacing of the float32 grid at and above a positive finite m: 2**-149 for m below the smallest normal."""
    return math.where(m < 1.1754943508222875e-38, 1.401298464324817e-45, m / _significand(m) * 1.1920928955078125e-07)


@kernel
def _spacing_below[F: fp](m: F) -> F:
    """The spacing of the grid below a positive finite m: half the spacing above when m is a power of two."""
    r = _significand(m)
    halved = m > 1.1754943508222875e-38 and r == 1.0
    return (m / r) * 5.960464477539063e-08 if halved else _spacing_above(m)


@kernel
def _next_up[F: fp](s: F) -> F:
    """The float32 next above a finite s: toward zero for a negative s, away from zero otherwise. Zero steps to the
    smallest subnormal."""
    m = -s if s < 0.0 else s
    mm = math.where(m > 0.0, m, 1.401298464324817e-45)
    return s + _spacing_below(mm) if s < 0.0 else s + _spacing_above(mm)


@kernel
def _next_down[F: fp](s: F) -> F:
    """The float32 next below a finite s: toward zero for a positive s, away from zero otherwise. Zero steps to the
    negative smallest subnormal."""
    m = -s if s < 0.0 else s
    mm = math.where(m > 0.0, m, 1.401298464324817e-45)
    return s - _spacing_below(mm) if s > 0.0 else s - _spacing_above(mm)


@kernel
def _scaled_pair[F: fp](a: F, b: F) -> tuple[F, F, F]:
    """a and b scaled up by 2**32 when both lie below 2**94, and the factor that scales the result back (1 otherwise). A
    larger pair is left alone: an inexact sum of it is at least 2**93, so its error and spacing are already normal."""
    small = (-a if a < 0.0 else a) < 1.9807040628566084e28 and (-b if b < 0.0 else b) < 1.9807040628566084e28
    scale = a * 0.0 + 4294967296.0 if small else a * 0.0 + 1.0
    unscale = a * 0.0 + 2.3283064365386963e-10 if small else a * 0.0 + 1.0
    return a * scale, b * scale, unscale


@kernel
def _sum_error[F: fp](a: F, b: F) -> F:
    """The exact error of a + b with a finite sum: a + b equals RN(a + b) plus this value, exactly.

    It is Dekker's Fast2Sum on the operands ordered by size. Its one difference stays in range wherever the sum does,
    where a difference of TwoSum overflows beside the largest float (a sum of -1.5 spacings and the largest float)."""
    total = a + b
    first = (-a if a < 0.0 else a) >= (-b if b < 0.0 else b)
    larger = a if first else b
    smaller = b if first else a
    return smaller - (total - larger)


@kernel
def _sum_down[F: fp](a: F, b: F) -> F:
    """a + b rounded toward minus infinity. An exact zero sum is -0 unless both operands are +0 (IEEE 754)."""
    x, y, unscale = _scaled_pair(a, b)
    total = a + b
    error = _sum_error(x, y)
    finite = a - a == 0.0 and b - b == 0.0
    plus_zero = a == 0.0 and b == 0.0 and 1.0 / a > 0.0 and 1.0 / b > 0.0
    lower = _next_down(x + y) * unscale if error < 0.0 else total
    overflow = total > 3.4028234663852886e38  # total is +inf: the exact sum lies above the largest float32
    positive = total * 0.0 + 0.0  # a +0 of the sum's own type
    zero = positive if plus_zero else -positive
    return math.where(
        not finite,
        total,
        math.where(overflow, 3.4028234663852886e38, math.where(total == 0.0 and error == 0.0, zero, lower)),
    )


@kernel
def _sum_up[F: fp](a: F, b: F) -> F:
    """a + b rounded toward plus infinity. An exact zero sum is +0 unless both operands are -0 (IEEE 754)."""
    x, y, unscale = _scaled_pair(a, b)
    total = a + b
    error = _sum_error(x, y)
    finite = a - a == 0.0 and b - b == 0.0
    minus_zero = a == 0.0 and b == 0.0 and 1.0 / a < 0.0 and 1.0 / b < 0.0
    upper = _next_up(x + y) * unscale if error > 0.0 else total
    overflow = total < -3.4028234663852886e38  # total is -inf: the exact sum lies below the smallest float32
    positive = total * 0.0 + 0.0  # a +0 of the sum's own type
    zero = -positive if minus_zero else positive
    return math.where(
        not finite,
        total,
        math.where(overflow, -3.4028234663852886e38, math.where(total == 0.0 and error == 0.0, zero, upper)),
    )


@kernel
def _sum_toward_zero[F: fp](a: F, b: F) -> F:
    """a + b rounded toward zero: toward minus infinity for a positive sum, toward plus infinity for a negative one. An
    exact zero sum is +0 unless both operands are -0 (IEEE 754)."""
    x, y, unscale = _scaled_pair(a, b)
    total = a + b
    error = _sum_error(x, y)
    finite = a - a == 0.0 and b - b == 0.0
    minus_zero = a == 0.0 and b == 0.0 and 1.0 / a < 0.0 and 1.0 / b < 0.0
    lower = _next_down(x + y) * unscale if error < 0.0 else total
    upper = _next_up(x + y) * unscale if error > 0.0 else total
    limit = 3.4028234663852886e38
    overflow_up = total > limit
    overflow_down = total < -limit
    positive = total * 0.0 + 0.0  # a +0 of the sum's own type
    zero = -positive if minus_zero else positive
    toward = lower if total > 0.0 else upper
    return math.where(
        not finite,
        total,
        math.where(
            overflow_up,
            limit,
            math.where(overflow_down, -limit, math.where(total == 0.0 and error == 0.0, zero, toward)),
        ),
    )


@kernel
def _operand_scale[F: fp](a: F, p: F) -> tuple[F, F]:
    """The power of two that scales the operand a for the exact product with an operand b, where p = a * b, and its
    reciprocal. Both operands go up by 2**32 when the product is tiny (below 2**-60) or an operand is below 2**-100, so
    the partial products and the error of the product stay normal; an operand above 2**90 goes down by 2**32, so that
    Veltkamp's split cannot overflow."""
    magnitude = -a if a < 0.0 else a
    tiny = (-p if p < 0.0 else p) < 8.673617379884035e-19
    up = tiny or magnitude < 7.888609052210118e-31
    down = magnitude > 1.2379400392853803e27
    factor = a * 0.0 + 4294967296.0 if up else a * 0.0 + 2.3283064365386963e-10 if down else a * 0.0 + 1.0
    inverse = a * 0.0 + 2.3283064365386963e-10 if up else a * 0.0 + 4294967296.0 if down else a * 0.0 + 1.0
    return factor, inverse


@kernel
def _scaled_product[F: fp](a: F, b: F, p: F) -> tuple[F, F, F]:
    """The operands a and b scaled for their exact product (_operand_scale), and the factor that scales that product
    back to a * b."""
    fa, ia = _operand_scale(a, p)
    fb, ib = _operand_scale(b, p)
    return a * fa, b * fb, ia * ib


@kernel
def _product_error[F: fp](x: F, y: F, q: F) -> F:
    """The exact error of x * y, where q is the float product rounded to nearest: Dekker's TwoProduct, with Veltkamp's
    split of each operand."""
    cx = 4097.0 * x
    xh = cx - (cx - x)
    xl = x - xh
    cy = 4097.0 * y
    yh = cy - (cy - y)
    yl = y - yh
    return ((xh * yh - q) + xh * yl + xl * yh) + xl * yl


@kernel
def _product_down[F: fp](a: F, b: F) -> F:
    """a * b rounded toward minus infinity. An exact zero product keeps the sign of the operands' product (IEEE 754). A
    nonzero product whose result is subnormal is the open range: it is not yet handled, so it is not claimed exact."""
    p = a * b
    x, y, unscale = _scaled_product(a, b, p)
    q = x * y
    error = _product_error(x, y, q)
    finite = a - a == 0.0 and b - b == 0.0
    exact_zero = a == 0.0 or b == 0.0
    lower = _next_down(q) * unscale if error < 0.0 else p
    return math.where(
        not finite or exact_zero,
        p,
        math.where(p > 3.4028234663852886e38, 3.4028234663852886e38, math.where(p < -3.4028234663852886e38, p, lower)),
    )


@kernel
def _product_up[F: fp](a: F, b: F) -> F:
    """a * b rounded toward plus infinity. An exact zero product keeps the sign of the operands' product (IEEE 754). A
    nonzero product whose result is subnormal is the open range: it is not yet handled, so it is not claimed exact."""
    p = a * b
    x, y, unscale = _scaled_product(a, b, p)
    q = x * y
    error = _product_error(x, y, q)
    finite = a - a == 0.0 and b - b == 0.0
    exact_zero = a == 0.0 or b == 0.0
    upper = _next_up(q) * unscale if error > 0.0 else p
    return math.where(
        not finite or exact_zero,
        p,
        math.where(p > 3.4028234663852886e38, p, math.where(p < -3.4028234663852886e38, -3.4028234663852886e38, upper)),
    )


@kernel
def _product_toward_zero[F: fp](a: F, b: F) -> F:
    """a * b rounded toward zero. An exact zero product keeps the sign of the operands' product (IEEE 754). A nonzero
    product whose result is subnormal is the open range: it is not yet handled, so it is not claimed exact."""
    p = a * b
    x, y, unscale = _scaled_product(a, b, p)
    q = x * y
    error = _product_error(x, y, q)
    finite = a - a == 0.0 and b - b == 0.0
    exact_zero = a == 0.0 or b == 0.0
    lower = _next_down(q) * unscale if error < 0.0 else p
    upper = _next_up(q) * unscale if error > 0.0 else p
    limit = 3.4028234663852886e38
    toward = lower if p > 0.0 else upper
    return math.where(not finite or exact_zero, p, math.where(p > limit, limit, math.where(p < -limit, -limit, toward)))


@kernel
def _quotient_remainder[F: fp](x: F, y: F, quotient: F) -> F:
    """The sign of x / y - quotient: the exact residual x - quotient * y (TwoProduct, then a difference whose sign is
    exact), times the sign of y."""
    ph = quotient * y
    residual = (x - ph) - _product_error(quotient, y, ph)
    return residual if y > 0.0 else -residual


@kernel
def _pair_scale[F: fp](a: F, b: F) -> tuple[F, F]:
    """The power of two both operands of a quotient are multiplied by, so their partial products stay normal: up by
    2**32 when an operand is below 2**-100 and none is above 2**90, down by 2**32 when one is above 2**90. A common
    factor leaves the quotient unchanged. The inverse of the factor is returned as well."""
    small = (-a if a < 0.0 else a) < 7.888609052210118e-31 or (-b if b < 0.0 else b) < 7.888609052210118e-31
    large = (-a if a < 0.0 else a) > 1.2379400392853803e27 or (-b if b < 0.0 else b) > 1.2379400392853803e27
    up = small and not large
    factor = a * 0.0 + 4294967296.0 if up else a * 0.0 + 2.3283064365386963e-10 if large else a * 0.0 + 1.0
    inverse = a * 0.0 + 2.3283064365386963e-10 if up else a * 0.0 + 4294967296.0 if large else a * 0.0 + 1.0
    return factor, inverse


@kernel
def _scaled_quotient[F: fp](a: F, b: F) -> tuple[F, F, F]:
    """The dividend and the divisor scaled by a common power of two (_pair_scale), so the partial products of the
    residual stay normal, and the quotient scaled by a further power of two where it is small or large, so its own
    spacing stays normal. The third value scales the quotient back."""
    q = a / b
    pair, _ = _pair_scale(a, b)
    scale_q, unscale = _operand_scale(q, q)
    return a * (pair * scale_q), b * pair, unscale


@kernel
def _quotient_down[F: fp](a: F, b: F) -> F:
    """a / b rounded toward minus infinity. A zero or non-finite operand takes the IEEE result directly. A nonzero
    quotient whose result is subnormal is the open range, not yet handled."""
    q = a / b
    x, y, unscale = _scaled_quotient(a, b)
    qs = x / y
    offset = _quotient_remainder(x, y, qs)
    regular = a - a == 0.0 and b - b == 0.0 and a != 0.0 and b != 0.0
    lower = _next_down(qs) * unscale if offset < 0.0 else q
    return math.where(
        not regular or q < -3.4028234663852886e38,
        q,
        math.where(q > 3.4028234663852886e38, 3.4028234663852886e38, lower),
    )


@kernel
def _quotient_up[F: fp](a: F, b: F) -> F:
    """a / b rounded toward plus infinity. A zero or non-finite operand takes the IEEE result directly. A nonzero
    quotient whose result is subnormal is the open range, not yet handled."""
    q = a / b
    x, y, unscale = _scaled_quotient(a, b)
    qs = x / y
    offset = _quotient_remainder(x, y, qs)
    regular = a - a == 0.0 and b - b == 0.0 and a != 0.0 and b != 0.0
    upper = _next_up(qs) * unscale if offset > 0.0 else q
    return math.where(
        not regular or q > 3.4028234663852886e38,
        q,
        math.where(q < -3.4028234663852886e38, -3.4028234663852886e38, upper),
    )


@kernel
def _quotient_toward_zero[F: fp](a: F, b: F) -> F:
    """a / b rounded toward zero. A zero or non-finite operand takes the IEEE result directly. A nonzero quotient whose
    result is subnormal is the open range, not yet handled."""
    q = a / b
    x, y, unscale = _scaled_quotient(a, b)
    qs = x / y
    offset = _quotient_remainder(x, y, qs)
    regular = a - a == 0.0 and b - b == 0.0 and a != 0.0 and b != 0.0
    lower = _next_down(qs) * unscale if offset < 0.0 else q
    upper = _next_up(qs) * unscale if offset > 0.0 else q
    limit = 3.4028234663852886e38
    toward = lower if q > 0.0 else upper
    return math.where(not regular, q, math.where(q > limit, limit, math.where(q < -limit, -limit, toward)))


@kernel
def _scaled_root[F: fp](x: F, r: F) -> tuple[F, F, F]:
    """The radicand and the root r = RN(sqrt(x)) scaled by the power of two of _operand_scale, the radicand by its
    square so that the root scales by the same factor. The third value scales the root back."""
    factor, unscale = _operand_scale(x, x)
    return x * factor * factor, r * factor, unscale


@kernel
def _root_remainder[F: fp](x: F, r: F) -> F:
    """The sign of x - r * r: the exact residual of the root r (TwoProduct), whose sign is exact."""
    rr = r * r
    return (x - rr) - _product_error(r, r, rr)


@kernel
def _root_down[F: fp](x: F, r: F) -> F:
    """sqrt(x) rounded toward minus infinity, from a root r that is the float nearest sqrt(x) or one beside it, as
    measured on Apple. The float above r is taken where its square does not pass x, and where the square of r passes
    x the float below it is taken, or the one below that: a float above the nearest one may lie 2 floats above the
    result. Zero, infinity and NaN take r. A root that is subnormal is the open range, not yet handled. The
    toward-zero rounding of a root is this one: a root is never negative."""
    xs, rs, unscale = _scaled_root(x, r)
    above, below = _next_up(rs), _next_down(rs)
    regular = x - x == 0.0 and x > 0.0
    kept = above * unscale if _root_remainder(xs, above) >= 0.0 else r
    stepped = _next_down(below) if _root_remainder(xs, below) < 0.0 else below
    lower = stepped * unscale if _root_remainder(xs, rs) < 0.0 else kept
    return lower if regular else r


@kernel
def _root_up[F: fp](x: F, r: F) -> F:
    """sqrt(x) rounded toward plus infinity, from a root r that is the float nearest sqrt(x) or one beside it, as
    `_root_down` takes it: the float below r is taken where its square is not below x, and where the square of r is
    below x the float above it is taken, or the one above that. Zero, infinity and NaN take r. A root that is
    subnormal is the open range, not yet handled."""
    xs, rs, unscale = _scaled_root(x, r)
    above, below = _next_up(rs), _next_down(rs)
    regular = x - x == 0.0 and x > 0.0
    kept = below * unscale if _root_remainder(xs, below) <= 0.0 else r
    stepped = _next_up(above) if _root_remainder(xs, above) > 0.0 else above
    upper = stepped * unscale if _root_remainder(xs, rs) > 0.0 else kept
    return upper if regular else r


@kernel
def _fma_nearest[F: fp](a: F, b: F, c: F) -> tuple[F, F, F, F, F, F]:
    """The float nearest the exact a * b + c, its two neighbours, and the sign of the exact value minus each of the
    three. An operand above 2**115 overflows the split of the product's error, which is part of the open range. The
    product's rounding p and its exact error pl, with uh + ul the exact p + c, make the exact value
    uh + ul + pl; each sign is that of the exact three-term sum (uh - candidate, ul, pl), where uh - candidate is exact
    next to uh."""
    p = a * b
    pl = _product_error(a, b, p)
    uh = p + c
    bb = uh - p
    ul = (p - (uh - bb)) + (c - bb)
    r0 = uh + (ul + pl)
    up = _next_up(r0)
    dn = _next_down(r0)
    return r0, up, dn, _sign_carrier(uh - r0, ul, pl), _sign_carrier(uh - up, ul, pl), _sign_carrier(uh - dn, ul, pl)


@kernel
def _plain_fused[F: fp](a: F, b: F, c: F) -> F:
    """a * b + c for operands the exact sums do not take. A finite product beside an infinite or NaN c is that c,
    whatever the rounded product overflowed to."""
    lone = a - a == 0.0 and b - b == 0.0 and c - c != 0.0
    return c if lone else a * b + c


@kernel
def _fma_down[F: fp](a: F, b: F, c: F) -> F:
    """a * b + c rounded toward minus infinity. An exact zero is -0 unless both terms are +0 (IEEE 754). A non-finite
    operand gives the IEEE a * b + c. Overflow and results below 2**-100 are not handled yet (see the module
    docstring)."""
    r0, up, dn, s0, s_up, _ = _fma_nearest(a, b, c)
    regular = r0 - r0 == 0.0 and a - a == 0.0 and b - b == 0.0 and c - c == 0.0
    positive = r0 * 0.0 + 0.0
    plus = 1.0 / (a * b) > 0.0 and 1.0 / c > 0.0
    rounded = up if s_up >= 0.0 else r0 if s0 >= 0.0 else dn
    plain = _plain_fused(a, b, c)
    return plain if not regular else (positive if plus else -positive) if r0 == 0.0 and s0 == 0.0 else rounded


@kernel
def _fma_up[F: fp](a: F, b: F, c: F) -> F:
    """a * b + c rounded toward plus infinity. An exact zero is +0 unless both terms are -0 (IEEE 754). Overflow and
    results below 2**-100 are not handled yet (see the module docstring)."""
    r0, up, dn, s0, _, s_dn = _fma_nearest(a, b, c)
    regular = r0 - r0 == 0.0 and a - a == 0.0 and b - b == 0.0 and c - c == 0.0
    positive = r0 * 0.0 + 0.0
    minus = 1.0 / (a * b) < 0.0 and 1.0 / c < 0.0
    rounded = dn if s_dn <= 0.0 else r0 if s0 <= 0.0 else up
    plain = _plain_fused(a, b, c)
    return plain if not regular else (-positive if minus else positive) if r0 == 0.0 and s0 == 0.0 else rounded


@kernel
def _fma_toward_zero[F: fp](a: F, b: F, c: F) -> F:
    """a * b + c rounded toward zero: toward minus infinity for a positive value, toward plus infinity for a negative
    one. An exact zero is +0 unless both terms are -0 (IEEE 754). Overflow and results below 2**-100 are not handled
    yet."""
    r0, up, dn, s0, s_up, s_dn = _fma_nearest(a, b, c)
    regular = r0 - r0 == 0.0 and a - a == 0.0 and b - b == 0.0 and c - c == 0.0
    positive = r0 * 0.0 + 0.0
    minus = 1.0 / (a * b) < 0.0 and 1.0 / c < 0.0
    value_positive = r0 > 0.0 or (r0 == 0.0 and s0 > 0.0)
    down = up if s_up >= 0.0 else r0 if s0 >= 0.0 else dn
    toward_up = dn if s_dn <= 0.0 else r0 if s0 <= 0.0 else up
    rounded = down if value_positive else toward_up
    plain = _plain_fused(a, b, c)
    return plain if not regular else (-positive if minus else positive) if r0 == 0.0 and s0 == 0.0 else rounded
