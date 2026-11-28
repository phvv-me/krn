from ... import math
from ..._internals.forms import RealVersioned
from ..._internals.operation import Container, add_row, operation
from ...compiler.dtypes import F32
from ...facts.targets import Apple
from ...frontend.declarations import intercepted_by_capture
from ...frontend.kernel import kernel
from ...frontend.scopes import libm as _libm
from ...types import f32, i32
from ...types.numbers.floating import fp
from ._erf_middle import _erf_middle
from ._erf_near import _erf_near
from ._erfc_far import _erfc_far
from ._erfc_tail import _erfc_tail
from ._two_prod import _two_prod
from ._two_to import _two_to
from .constants import ERF_NEAR, ERF_NEAR_TERMS
from .copysign import copysign
from .polyval import polyval
from .where import where


@kernel
def _two_sum(a, b):
    """The rounded sum of a and b and its exact error."""
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


@kernel
def _dd_add(ah, al, bh, bl):
    """The double-float sum of (ah, al) and (bh, bl)."""
    s, e = _two_sum(ah, bh)
    e = e + (al + bl)
    hi = s + e
    return hi, e - (hi - s)


@kernel
def _dd_mul(ah, al, bh, bl):
    """The double-float product of (ah, al) and (bh, bl)."""
    p, e = _two_prod(ah, bh)
    return p, e + (ah * bl + al * bh)


@kernel
def _dd_step(ph, pl, rh, rl, c):
    """p * r + c in double-float, for a double-float p and r and a float c."""
    mh, ml = _dd_mul(ph, pl, rh, rl)
    return _dd_add(mh, ml, c, mh * 0.0)


@kernel
def _exp_dd_raw(xh, xl):
    """exp(xh + xl) = (hi + lo) * 2**k as a double-float (hi, lo) of order one, and the integer k, for an argument
    clipped below at -100: the exponent k = round(x / ln 2), the remainder in double-float, and its degree-8 Taylor
    polynomial in double-float. The scale 2**k is left to the caller, so no intermediate is subnormal on Apple."""
    xh = where(xh < -100.0, -100.0, xh)
    k = where(xh < 0.0, xh * 1.4426950408889634 - 0.5, xh * 1.4426950408889634 + 0.5).to(i32)
    kf = k.to(f32)
    rh, e1 = _two_sum(xh, -(kf * 6.93145751953125e-01))
    r_h, r_l = _two_sum(rh, (e1 + xl) - kf * 1.4286068203094172e-06)
    ph = r_h * 0.0 + 2.48015873e-05
    pl = r_h * 0.0
    ph, pl = _dd_step(ph, pl, r_h, r_l, r_h * 0.0 + 1.984126984e-04)
    ph, pl = _dd_step(ph, pl, r_h, r_l, r_h * 0.0 + 1.388888889e-03)
    ph, pl = _dd_step(ph, pl, r_h, r_l, r_h * 0.0 + 8.333333333e-03)
    ph, pl = _dd_step(ph, pl, r_h, r_l, r_h * 0.0 + 4.166666667e-02)
    ph, pl = _dd_step(ph, pl, r_h, r_l, r_h * 0.0 + 1.666666667e-01)
    ph, pl = _dd_step(ph, pl, r_h, r_l, r_h * 0.0 + 5.0e-01)
    ph, pl = _dd_step(ph, pl, r_h, r_l, r_h * 0.0 + 1.0)
    ph, pl = _dd_step(ph, pl, r_h, r_l, r_h * 0.0 + 1.0)
    return ph, pl, k


@kernel
def _erfc_tail_dd(ax):
    """fdlibm's erfc on [1.25, inf) with its two exponentials combined into one double-float exp, of the argument
    -z * z - 9/16 + (z - t) * (z + t) + R / S, then divided by t: the only rounding left is the final one."""
    t = where(ax < 1.25, 1.25, where(ax < 28.0, ax, 28.0))
    s = 1.0 / (t * t)
    numerator = polyval(
        s,
        (
            -9.86494403484714822705e-03,
            -6.93858572707181764372e-01,
            -1.05586262253232909814e01,
            -6.23753324503260060396e01,
            -1.62396669462573470355e02,
            -1.84605092906711035994e02,
            -8.12874355063065934246e01,
            -9.81432934416914548592e00,
        ),
    )
    denominator = polyval(
        s,
        (
            1.0,
            1.96512716674392571292e01,
            1.37657754143519042600e02,
            4.34565877475229228821e02,
            6.45387271733267880336e02,
            4.29008140027567833386e02,
            1.08635005541779435134e02,
            6.57024977031928170135e00,
            -6.04244152148580987438e-02,
        ),
    )
    numerator_far = polyval(
        s,
        (
            -9.86494292470009928597e-03,
            -7.99283237680523006574e-01,
            -1.77579549177547519889e01,
            -1.60636384855821916062e02,
            -6.37566443368389627722e02,
            -1.02509074650356538176e03,
            -4.83519191608651397019e02,
        ),
    )
    denominator_far = polyval(
        s,
        (
            1.0,
            3.03380607434824582924e01,
            3.25792512996573918826e02,
            1.53672958608443695994e03,
            3.19985821950859553908e03,
            2.55305040643316442583e03,
            4.74528541206955367215e02,
            -2.24409524465858183362e01,
        ),
    )
    num = where(t < 2.857142857142857, numerator, numerator_far)
    den = where(t < 2.857142857142857, denominator, denominator_far)
    qh = num / den
    ph, pe = _two_prod(qh, den)
    qlo = ((num - ph) - pe) / den
    c = t * 4097.0
    z = c - (c - t)
    ah, al = _two_sum(-(z * z), -0.5625)
    sh, se = _two_sum(z, t)
    bh, bl = _dd_mul(z - t, z * 0.0, sh, se)
    bh, bl = _dd_add(bh, bl, qh, qlo)
    p1h, p1l, k1 = _exp_dd_raw(ah, al)
    p2h, p2l, k2 = _exp_dd_raw(bh, bl)
    pdh, pdl = _dd_mul(p1h, p1l, p2h, p2l)
    denominator = (pdh + pdl) / t
    kk = k1 + k2
    half = (kk.to(f32) * 0.5).to(i32)
    return denominator * _two_to(half) * _two_to(kk - half)


@RealVersioned
@_libm
@operation
def erfc[F: fp](x: F) -> F:
    """The complementary error function, 1 - erf(x): 2 at -inf, 0 at inf, NaN at NaN.

    Apple, scalar and Vector or Tensor forms: fdlibm's s_erf.c, the same approximations as erf, with
    erfc(-x) = 2 - erfc(x), and the exponential tail in double-float (one exp of the combined argument, the division
    by x in double-float).
    Measured on apple_m4 by sampling 4,194,304 uniform float32 in [-6, 6] against float64: 2.49 ulp worst, at x = 0.814
    (the near branch, which is the erf approximation); over 1,244,694 uniform float32 in [1.25, 28): 1.95 ulp worst, at
    x = 1.322. Apple, tile forms: the same approximations with the tail's two exponentials taken from the device's exp,
    5.41 ulp worst near x = 1.32, since the tile printer does not yet lower the nested calls of the double-float tail.
    Results below 2**-126 read as zero.
    """
    intercepted_by_capture("math.erfc")


@add_row(erfc, Apple, operands=frozenset({F32}), kinds=frozenset({Container.TILE}))
def _erfc_apple[F: fp](x: F) -> F:
    ax = copysign(x, 1.0)
    small = _erf_near(ax)
    near = (ax * (1.0 + small) - 1.0) * -1.0 if ax < 0.25 else (ax * small + (ax - 0.5) - 0.5) * -1.0
    middle = (_erf_middle(ax) - 1.54937088489532470703e-01) * -1.0
    tail = _erfc_tail(ax)
    value = near if ax < 0.84375 else middle if ax < 1.25 else tail
    return x if x != x else value if x >= 0.0 else (value - 2.0) * -1.0


@add_row(erfc, Apple, operands=frozenset({F32}), kinds=frozenset({Container.SCALAR, Container.TENSOR}))
def _erfc_apple_dd[F: fp](x: F) -> F:
    ax = copysign(x, 1.0)
    small = _erf_near(ax)
    near = (ax * (1.0 + small) - 1.0) * -1.0 if ax < 0.25 else (ax * small + (ax - 0.5) - 0.5) * -1.0
    middle = (_erf_middle(ax) - 1.54937088489532470703e-01) * -1.0
    tail = _erfc_tail_dd(ax)
    value = near if ax < 0.84375 else middle if ax < 1.25 else tail
    return x if x != x else value if x >= 0.0 else (value - 2.0) * -1.0


@erfc.on(Apple, method="approx")
def _(x: f32):
    """The approximate erfc of an f32 on an Apple GPU: erf's polynomial near 0, a scaled series past it.

    1 - x ERF_NEAR_TERMS(x**2) below ERF_NEAR; past it `_erfc_far` of the exact square of |x|, and 2 minus that for a
    negative x. Within 6.4e-7 relative on [-3, 10] in a float32 simulation."""
    size = math.abs(x)
    near = 1.0 - x * math.polyval(x * x, ERF_NEAR_TERMS)
    held = math.fmax(size, ERF_NEAR)
    z = held * held
    tail = _erfc_far(z, math.fma(held, held, -z), 1.0 / held)
    far = 2.0 - tail if x < 0.0 else tail
    return near if size < ERF_NEAR else (far if size == size else size)
