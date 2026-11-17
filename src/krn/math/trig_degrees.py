"""Trigonometry in degrees, cosm1, sinc and radian of scipy.special and torch.special, as plain krn code over the
pi-scaled functions of `krn.math`. An angle is reduced modulo 180 degrees by an exact subtraction, the sign of the
removed half turns is applied to sine and cosine, and the reduced angle is evaluated from its complementary angle when
it exceeds 45 degrees, so a value near zero or near a pole keeps its digits. Multiples of 90 degrees are exact."""

from krn import math
from krn._internals.forms import Analytic, Binary, Unary
from krn._internals.operation import operation, specialize
from krn.compiler.dtypes import F16
from krn.facts.targets import Target
from krn.types import f32
from krn.types.numbers.floating import fp


@operation
def _half_turn_remainder[F: fp](x: F) -> F:
    """x reduced modulo 180 into [-90, 90] degrees: x minus 180 times the nearest integer, exact near a multiple."""
    return x - 180.0 * math.floor(x / 180.0 + 0.5)


@operation
def _half_turn_sign[F: fp](x: F) -> F:
    """(-1) to the power of the nearest integer to x / 180: the sign that the removed half turns leave on sine and
    cosine."""
    count = math.floor(x / 180.0 + 0.5)
    odd = count - 2.0 * math.floor(count * 0.5) != 0.0
    return math.where(odd, x * 0.0 - 1.0, x * 0.0 + 1.0)


@operation
def _pi_trig[F: fp](r: F) -> tuple[F, F, F, F]:
    """sin, cos, tan and cot of pi r / 180 for r in [-90, 90] degrees. Beyond 45 degrees each comes from the
    complementary angle, (90 - |r|) / 180, whose numerator is exact, so the function that is small there keeps its
    relative accuracy (dividing by 180 first would round the distance to a pole, and with it the digits of the small
    value)."""
    a = math.abs(r)
    near = a > 45.0
    v = math.where(near, (90.0 - a) / 180.0, a / 180.0)
    sine_v = math.sinpi(v)
    cosine_v = math.cospi(v)
    sign = math.where(r < 0.0, r * 0.0 - 1.0, r * 0.0 + 1.0)
    sine = sign * math.where(near, cosine_v, sine_v)
    cosine = math.where(near, sine_v, cosine_v)
    tangent = sign * math.where(near, cosine_v / sine_v, sine_v / cosine_v)
    cotangent = sign * math.where(near, sine_v / cosine_v, cosine_v / sine_v)
    return sine, cosine, tangent, cotangent


@Unary
@operation
def sindg[F: fp](x: F) -> F:
    """The sine of x degrees: exact 0, 1 and -1 at the multiples of 90 degrees; NaN and infinity give NaN. Measured on
    apple_m4 in float32 against scipy float64 over x in [-720, 720]: relative error 1.5e-7 (absolute 1.2e-7); the test
    bound is relative 1e-6 with an absolute floor of 1e-6."""
    sine, _, _, _ = _pi_trig(_half_turn_remainder(x))
    return _half_turn_sign(x) * sine


@Unary
@operation
def cosdg[F: fp](x: F) -> F:
    """The cosine of x degrees: exact 1, 0 and -1 at multiples of 90 degrees; NaN and infinity give NaN. Measured on
    apple_m4 in float32 against scipy float64 over x in [-720, 720]: relative error 1.2e-7; the test bound is relative
    1e-6 with an absolute floor of 1e-6."""
    _, cosine, _, _ = _pi_trig(_half_turn_remainder(x))
    return _half_turn_sign(x) * cosine


@Unary
@operation
def tandg[F: fp](x: F) -> F:
    """The tangent of x degrees, with the poles at odd multiples of 90 degrees given as plus infinity, as scipy's
    tandg gives them; NaN and infinity give NaN. Measured on apple_m4 in float32 against scipy float64 over x in
    [-720, 720]: relative error 2.3e-7, the poles exact; the test bound is relative 1e-6 with an absolute floor of
    1e-6."""
    r = _half_turn_remainder(x)
    _, _, tangent, _ = _pi_trig(r)
    return math.where(math.abs(r) == 90.0, math.inf, tangent)


@Unary
@operation
def cotdg[F: fp](x: F) -> F:
    """The cotangent of x degrees: plus infinity at the multiples of 180 degrees, zero at odd multiples of 90 degrees;
    NaN and infinity give NaN. Measured on apple_m4 in float32 against scipy float64 over x in [-720, 720]: relative
    error 2.5e-7; the test bound is relative 1e-6 with an absolute floor of 1e-6."""
    _, _, _, cotangent = _pi_trig(_half_turn_remainder(x))
    return cotangent


@operation
def radian[F: fp](d: F, m: F, s: F) -> F:
    """The angle of d degrees, m minutes and s seconds in radians: (d + m / 60 + s / 3600) pi / 180. The test bound is
    relative 1e-6 with an absolute floor of 1e-6, over d in [-180, 180] and m, s in [0, 60)."""
    return (d + m / 60.0 + s / 3600.0) * 0.017453292519943295


@Analytic
@operation
def cosm1[F: fp](x: F) -> F:
    """cos(x) - 1, accurate near zero: -2 sin(x / 2)**2, so a small x keeps its digits; NaN and infinity give NaN.
    Measured on apple_m4 in float32 against scipy float64 over x in [-3, 3]: relative error 3.2e-7 (absolute 4.5e-7);
    the test bound is relative 1e-6 with an absolute floor of 1e-6."""
    s = math.sin(x * 0.5)
    return -2.0 * s * s


@Analytic
@operation
def sinc[F: fp](x: F) -> F:
    """The normalized sinc, sin(pi x) / (pi x), with the value 1 at zero (torch.special.sinc and numpy's sinc agree);
    integers other than zero give zero to the precision of sinpi. Measured on apple_m4 in float32 against numpy float64
    over x in [-3, 3]: relative error 1.9e-7; the test bound is relative 1e-6 with an absolute floor of 1e-6."""
    return math.where(x == 0.0, x * 0.0 + 1.0, math.sinpi(x) / (3.141592653589793 * x))


@Binary
@operation
def diric[F: fp](x: F, n: F) -> F:
    """The Dirichlet kernel sin(n x / 2) / (n sin(x / 2)) of scipy.special.diric, for an integer n >= 1. The argument is
    reduced to x = 2 pi k + r with |r| <= pi by a split 2 pi, so the zeros of sin(x / 2) are exact: there the value is
    the limit (-1)**((n - 1) k). A non-integer or non-positive n gives NaN. Measured against scipy float64 on the test
    grid, in float32 on apple_m4 and neon: absolute 2.1e-7 (1.1e-7 on neon), since the function is at most one in
    magnitude. In float64 on neon it is 3.3e-16 from a 60-digit reference, while scipy's own float64 values differ from
    that reference by 3.5e-14 on the same grid, so the test bound is 1e-12 against scipy."""
    turns = math.rint(x / 6.283185307179586)
    r = (x - turns * 6.28125) - turns * 0.0019353071795864769
    half = r * 0.5
    ratio = math.where(r == 0.0, r * 0.0 + 1.0, math.sin(n * half) / (n * math.sin(half)))
    product = (n - 1.0) * turns
    odd = math.floor(product * 0.5) * 2.0 != product
    value = math.where(odd, -ratio, ratio)
    return math.where((n >= 1.0) and (n == math.floor(n)), value, math.nan)


@specialize(diric, Target, operands=frozenset({F16}))
def _diric_half[F: fp](x: F, n: F) -> F:
    """Half precision computed in float32 and rounded once: the reduction of n x / 2 loses the digits a half holds."""
    return diric(x.to(f32), n.to(f32)).to(x.dtype)
