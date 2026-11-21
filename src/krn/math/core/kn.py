from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...frontend.kernel import kernel
from ...types import i32
from ...types.numbers.floating import fp
from ._k0_large_ratio import _k0_large_ratio
from ._k1_large_ratio import _k1_large_ratio
from .k0 import k0
from .k1 import k1


@kernel
def _k0_scaled[F: fp](x: F) -> F:
    """K0(x) times e**x: the series on (0, 1] times e**x, and beyond 1 the rational in 1 / x without its e**-x, so the
    value stays in range where K0 itself underflows in float32."""
    return math.where(x <= 1.0, k0(x) * math.exp(x), (_k0_large_ratio(1.0 / x) + 1.0) / math.sqrt(x))


@kernel
def _k1_scaled[F: fp](x: F) -> F:
    """K1(x) times e**x, as _k0_scaled, with the constant Boost's K1 adds to its rational."""
    return math.where(x <= 1.0, k1(x) * math.exp(x), (_k1_large_ratio(1.0 / x) + 1.45034217834472656) / math.sqrt(x))


@Binary
@operation
def kn[F: fp](n: F, x: F) -> F:
    """The modified Bessel function of the second kind of an integer order n, even in n, from 0 to 255: infinite at
    zero, zero at infinity, and NaN below zero. It is NaN for a non-integer order, where scipy keeps the integer part,
    and beyond order 255 (scipy kn). The ratio r(k) = K(k+1) / K(k) follows r(k) = 1 / r(k-1) + 2k / x from K1 / K0,
    which never leaves the range of float32, and the product of the ratios, kept as a mantissa with a power-of-two
    exponent, gives K(n) / K(0) without underflowing the seeds where K0 and K1 themselves underflow (x above about 86).

    Approximate, measured on apple_m4 over a dense grid of float32 values: 30 ulp (29 measured). Float64 matches mpmath
    to about 1e-15 wherever scipy's kn overflows to inf at a finite value (eight points on the test grid).
    """
    order = math.abs(n)
    # 1.0 in x's type; unlike x * 0.0 it is never NaN, so the exponent stays an integer for every x
    one = math.abs(math.copysign(1.0, x))
    scaled = _k0_scaled(x)
    ratio = _k1_scaled(x) / scaled
    mant = one
    expo = one - one
    value_mant = mant
    value_expo = expo
    for k in range(0, 255):
        mant = mant * ratio
        big = math.abs(mant) > 1.152921504606846976e18
        mant = math.where(big, mant * 8.673617379884035472e-19, mant)
        expo = math.where(big, expo + 60.0, expo)
        small = math.abs(mant) < 8.673617379884035472e-19
        mant = math.where(small, mant * 1.152921504606846976e18, mant)
        expo = math.where(small, expo - 60.0, expo)
        value_mant = math.where(order == k + 1, mant, value_mant)
        value_expo = math.where(order == k + 1, expo, value_expo)
        ratio = 1.0 / ratio + (2 * (k + 1)) / x
    safe = math.where(math.abs(x) < 1000.0, x, one)
    shift = math.floor(
        safe * 1.4426950408889634 + 0.5
    )  # e**-x = e**r * 2**-shift, with r = -x + shift ln 2 in [-0.35, 0.35]
    r = -safe + shift * 0.693359375 + shift * -2.1219444005469058e-4
    value = math.ldexp(scaled * value_mant * math.exp(r), (value_expo - shift).to(i32))
    value = math.where(x == 0.0, math.inf, value)
    value = math.where(math.abs(x) >= 1000.0, 0.0, value)
    return math.where((x < 0.0) or (x != x) or (order > 255.0) or (order != math.floor(order)), math.nan, value)
