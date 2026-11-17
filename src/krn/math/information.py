"""Entropy, divergence, robust-loss and Box-Cox functions of scipy.special. Each is plain krn code over the strict
primitives of `krn.math`, so every target that runs those runs these, and each keeps scipy's special cases."""

from krn import math
from krn._internals.forms import Binary, Quotient, Unary
from krn._internals.operation import operation
from krn.frontend.kernel import kernel
from krn.types.numbers.floating import fp


@kernel
def _exprel[F: fp](a: F) -> F:
    """(e**a - 1) / a: one at zero, infinity at positive infinity, and expm1(a) / a elsewhere; beyond 88, where expm1
    overflows, e**a / a is e**(a - 88) times e**88 / a, so no intermediate overflows."""
    return math.where(
        a == 0.0,
        1.0,
        math.where(
            a == math.inf,
            math.inf,
            math.where(a > 88.0, math.exp(a - 88.0) * (1.6516362549940e38 / a), math.expm1(a) / a),
        ),
    )


@kernel
def _log1p_over[F: fp](lmbda: F, y: F) -> F:
    """log(1 + lmbda * y) / lmbda: y times log1p(u) / u for the product u = lmbda * y, y itself where u is zero (a
    subnormal product flushes), the fused base where u is at most -1/2, and log|lmbda| + log|y| when u overflows."""
    u = lmbda * y
    return math.where(
        u > -0.5,
        math.where(
            u == 0.0,
            y,
            math.where(
                math.isfinite(u), y * (math.log1p(u) / u), (math.log(math.abs(lmbda)) + math.log(math.abs(y))) / lmbda
            ),
        ),
        math.log(math.fma(lmbda, y, 1.0)) / lmbda,
    )


@kernel
def _box_transform[F: fp](log_x: F, lmbda: F) -> F:
    """(e**(lmbda * log_x) - 1) / lmbda for a nonzero lmbda of magnitude at least 1e-19: log_x times exprel of the
    product while that product is at most 88, the exact e**product / lmbda beyond it, and expm1 of the product over
    lmbda when log_x is infinite."""
    product = lmbda * log_x
    return math.where(
        math.isfinite(log_x) and math.isfinite(product),
        math.where(
            product > 88.0,
            math.copysign(math.exp(product - math.log(math.abs(lmbda))), lmbda),
            log_x * _exprel(product),
        ),
        math.expm1(product) / lmbda,
    )


@kernel
def _divergence_series[F: fp](t: F) -> F:
    """Sum of (-t)**j / ((j + 2) * (j + 1)) for j below 100, so that (1 + t) * log1p(t) - t is t**2 times it: at
    |t| = 3/4 the last term is 6e-17 of the first."""
    power = t * 0.0 + 1.0
    total = t * 0.0
    for j in range(100):
        total = total + power / ((j + 2) * (j + 1))
        power = power * -t
    return total


@Unary
@operation
def exprel[F: fp](x: F) -> F:
    """(e**x - 1) / x, which tends to one at zero; infinity at positive infinity and zero at negative infinity.

    Precise, measured on apple_m4 over a dense grid of float32 values: 3 ulp.
    """
    return _exprel(x)


@Quotient
@operation
def xlogy[F: fp](x: F, y: F) -> F:
    """x * log(y), and zero where x is zero unless y is NaN, so 0 * log(0) is 0 and 0 * log(inf) is 0 (scipy xlogy).

    Precise, measured on apple_m4 over a dense grid of float32 pairs: 3 ulp.
    """
    return math.where(x == 0.0, math.where(math.isnan(y), math.nan, 0.0), x * math.log(y))


@Quotient
@operation
def xlog1py[F: fp](x: F, y: F) -> F:
    """x * log(1 + y), and zero where x is zero unless y is NaN, so 0 * log1p(-1) is 0 (scipy xlog1py).

    Precise, measured on apple_m4 over a dense grid of float32 pairs: 4 ulp.
    """
    return math.where(x == 0.0, math.where(math.isnan(y), math.nan, 0.0), x * math.log1p(y))


@Unary
@operation
def entr[F: fp](x: F) -> F:
    """-x * log(x) for x above zero, zero at zero (either sign), -infinity below zero, and NaN for NaN (scipy entr).

    Precise, measured on apple_m4 over a dense grid of float32 values: 2 ulp.
    """
    return math.where(
        x > 0.0,
        -x * math.log(x),
        math.where(x == 0.0, 0.0, math.where(x < 0.0, -math.inf, math.nan)),
    )


@Binary
@operation
def rel_entr[F: fp](x: F, y: F) -> F:
    """x * log(x / y) for positive x and y, through log1p((x - y) / y) within half of y, and through log(x / y) beyond;
    zero for x zero and y not below zero; infinity when x or y is below zero, or x is positive and y is zero; NaN when
    either is NaN (scipy rel_entr).

    Precise, measured on apple_m4 over a dense grid of float32 pairs: 4 ulp.
    """
    near = x * math.log1p((x - y) / y)
    ratio = x / y
    far = x * math.where(ratio > 1e-30 and ratio < 1e30, math.log(ratio), math.log(x) - math.log(y))
    return math.where(
        math.isnan(x) or math.isnan(y),
        math.nan,
        math.where(
            x < 0.0 or y < 0.0,
            math.inf,
            math.where(x == 0.0, 0.0, math.where(y == 0.0, math.inf, math.where(math.abs(x - y) < 0.5 * y, near, far))),
        ),
    )


@Binary
@operation
def kl_div[F: fp](x: F, y: F) -> F:
    """x * log(x / y) - x + y for positive x and y, computed as y * t**2 * S(t) with t = (x - y) / y while |t| is below
    3/4, so the difference of nearby terms does not cancel; y for x zero and y not below zero; infinity when x or y is
    below zero, or x is positive and y is zero; NaN when either is NaN (scipy kl_div).

    Precise, measured on apple_m4 over a dense grid of float32 pairs: 12 ulp, the worst just past the series radius,
    where the two terms of the far form cancel by about a factor of four.
    """
    t = (x - y) / y
    near = y * t * t * _divergence_series(t)
    ratio = x / y
    far = x * math.where(ratio > 1e-30 and ratio < 1e30, math.log(ratio), math.log(x) - math.log(y)) - x + y
    return math.where(
        math.isnan(x) or math.isnan(y),
        math.nan,
        math.where(
            x < 0.0 or y < 0.0,
            math.inf,
            math.where(x == 0.0, y, math.where(y == 0.0, math.inf, math.where(math.abs(x - y) < 0.75 * y, near, far))),
        ),
    )


@Binary
@operation
def huber[F: fp](delta: F, r: F) -> F:
    """Huber's loss: r * r / 2 for |r| at most delta, delta * (|r| - delta / 2) beyond; infinity for a negative delta
    (scipy huber).

    Precise, measured on apple_m4 over a dense grid of float32 pairs: 1 ulp.
    """
    return math.where(
        delta < 0.0,
        math.inf,
        math.where(math.abs(r) <= delta, 0.5 * r * r, delta * (math.abs(r) - 0.5 * delta)),
    )


@Binary
@operation
def pseudo_huber[F: fp](delta: F, r: F) -> F:
    """The pseudo-Huber loss, delta**2 * (sqrt(1 + (r / delta)**2) - 1), computed without overflow or cancellation: as
    |r| squared over 1 + sqrt(1 + (r / delta)**2) inside |r| < delta, and as delta * |r| over sqrt(1 + (delta / r)**2)
    + delta / |r| beyond. Zero for a zero delta or r, infinity for a negative delta, and NaN for an infinite delta
    (scipy pseudo_huber).

    Precise, measured on apple_m4 over a dense grid of float32 pairs: 3 ulp.
    """
    t = math.abs(r) / delta
    s = delta / math.abs(r)
    near = math.abs(r) * (math.abs(r) / (1.0 + math.sqrt(1.0 + t * t)))
    far = math.abs(r) * (delta / (math.sqrt(1.0 + s * s) + s))
    finite = math.where(math.abs(r) < delta, near, far)
    return math.where(
        delta < 0.0,
        math.inf,
        math.where(delta == 0.0 or r == 0.0, 0.0, math.where(math.isfinite(delta), finite, math.nan)),
    )


@Binary
@operation
def boxcox[F: fp](x: F, lmbda: F) -> F:
    """The Box-Cox transform, (x**lmbda - 1) / lmbda, and log(x) where lmbda is below 1e-19 in magnitude, as scipy
    takes it; NaN for a negative x (scipy boxcox).

    Approximate, measured on apple_m4 over a dense grid of float32 pairs: 198 ulp, the worst at large |lmbda * log(x)|;
    the float32 product and log carry that error, so the bound grows with the product.
    """
    return math.where(math.abs(lmbda) < 1e-19, math.log(x), _box_transform(math.log(x), lmbda))


@Binary
@operation
def boxcox1p[F: fp](x: F, lmbda: F) -> F:
    """The Box-Cox transform of 1 + x, ((1 + x)**lmbda - 1) / lmbda, and log1p(x) where lmbda is below 1e-19 in
    magnitude, as scipy takes it; NaN below x = -1 (scipy boxcox1p).

    Approximate, measured on apple_m4 over a dense grid of float32 pairs: 223 ulp, the worst at large
    |lmbda * log1p(x)|; the float32 product and log carry that error, so the bound grows with the product.
    """
    return math.where(math.abs(lmbda) < 1e-19, math.log1p(x), _box_transform(math.log1p(x), lmbda))


@Binary
@operation
def inv_boxcox[F: fp](y: F, lmbda: F) -> F:
    """The inverse Box-Cox transform, (lmbda * y + 1)**(1 / lmbda), and exp(y) at a zero lmbda; NaN where the base is
    negative (scipy inv_boxcox).

    Approximate, measured on apple_m4 over a dense grid of float32 pairs: 250 ulp, the worst where the float32 log of
    the base, divided by lmbda, is large; its error is that of the log, scaled by 1 / lmbda.
    """
    return math.where(lmbda == 0.0, math.exp(y), math.exp(_log1p_over(lmbda, y)))


@Binary
@operation
def inv_boxcox1p[F: fp](y: F, lmbda: F) -> F:
    """The inverse Box-Cox transform shifted by one, (1 + lmbda * y)**(1 / lmbda) - 1, and expm1(y) at a zero lmbda;
    NaN where the base is negative (scipy inv_boxcox1p).

    Approximate, measured on apple_m4 over a dense grid of float32 pairs: 250 ulp, the worst where the float32 log of
    the base, divided by lmbda, is large; its error is that of the log, scaled by 1 / lmbda.
    """
    return math.where(lmbda == 0.0, math.expm1(y), math.expm1(_log1p_over(lmbda, y)))
