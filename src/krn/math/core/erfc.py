from ..._internals.forms import RealVersioned
from ._base import CPU, NV, Apple, _libm, f32, fp, i32, intercepted_by_capture, kernel, math, operation
from ._erf_middle import _erf_middle
from ._erf_near import _erf_near
from ._erfc_tail import _erfc_ratio
from ._two_prod import _two_prod
from ._two_sum import _two_sum
from ._two_to import _two_to
from .constants import ERF_NEAR, ERF_NEAR_TERMS
from .copysign import copysign
from .functions import _erfc_far
from .where import where


@kernel
def _dd_add[F: f32](ah: F, al: F, bh: F, bl: F) -> tuple[F, F]:
    """The double-float sum of (ah, al) and (bh, bl)."""
    s, e = _two_sum(ah, bh)
    e = e + (al + bl)
    hi = s + e
    return hi, e - (hi - s)


@kernel
def _dd_mul[F: f32](ah: F, al: F, bh: F, bl: F) -> tuple[F, F]:
    """The double-float product of (ah, al) and (bh, bl)."""
    p, e = _two_prod(ah, bh)
    return p, e + (ah * bl + al * bh)


@kernel
def _dd_step[F: f32](ph: F, pl: F, rh: F, rl: F, c: F) -> tuple[F, F]:
    """p * r + c in double-float, for a double-float p and r and a float c."""
    mh, ml = _dd_mul(ph, pl, rh, rl)
    return _dd_add(mh, ml, c, mh * 0.0)


@kernel
def _exp_dd_raw[F: f32](xh: F, xl: F):
    """exp(xh + xl) = (hi + lo) * 2**k as a double-float (hi, lo) of order one, and the integer k, for an argument
    clipped below at -100: the exponent k = round(x / ln 2), the remainder in double-float, and its degree-8 Taylor
    polynomial in double-float."""
    xh = where(xh < -100.0, -100.0, xh)
    k = (xh * 1.4426950408889634 - 0.5 if xh < 0.0 else xh * 1.4426950408889634 + 0.5).to(i32)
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
def _erfc_tail_dd[F: f32](ax: F) -> F:
    """fdlibm's erfc on [1.25, inf) with its two exponentials combined into one double-float exp, of the argument
    -z * z - 9/16 + (z - t) * (z + t) + R / S, then divided by t: the only rounding left is the final one."""
    t = where(ax < 1.25, 1.25, where(ax < 28.0, ax, 28.0))
    num, den = _erfc_ratio(t)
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
    """The complementary error function, 1 - erf(x): 2 at -inf, 0 at inf, NaN at NaN."""
    intercepted_by_capture("math.erfc")


erfc.within(f32, approx={Apple: 8.5}, precise={NV: 4.42, Apple: 2.8, CPU: 2.85})


@erfc.on(Apple)
def _(x: f32):
    """erfc of an f32 on an Apple GPU: polynomials below 1.25, fdlibm's tail in double-float past it."""
    ax = copysign(x, 1.0)
    small = _erf_near(ax)
    near = (ax * (1.0 + small) - 1.0) * -1.0 if ax < 0.25 else (ax * small + (ax - 0.5) - 0.5) * -1.0
    middle = (_erf_middle(ax) - 1.54937088489532470703e-01) * -1.0
    tail = _erfc_tail_dd(ax)
    value = near if ax < 0.84375 else middle if ax < 1.25 else tail
    return x if x != x else value if x >= 0.0 else (value - 2.0) * -1.0


@erfc.on(Apple, method="approx")
def _(x: f32):
    """The approximate erfc of an f32 on an Apple GPU: erf's polynomial near 0, a scaled series past it."""
    size = math.abs(x)
    near = 1.0 - x * math.poly(x * x, ERF_NEAR_TERMS)
    held = math.fmax(size, ERF_NEAR)
    z = held * held
    tail = _erfc_far(z, math.fma(held, held, -z), 1.0 / held)
    far = 2.0 - tail if x < 0.0 else tail
    return near if size < ERF_NEAR else (far if size == size else size)
