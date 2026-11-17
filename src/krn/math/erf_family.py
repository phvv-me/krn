"""The inverse error functions and the scaled complementary error function of scipy.special, as plain krn code over the
strict primitives of `krn.math`. erfinv and erfcinv start from Giles's single-precision approximation of the inverse
error function, whose tail variable is -log of the product of the operand's two complements, and take four Newton
steps: on erf where erf resolves the step, and on log erfc of the exact complement in the tail. erfcx is exp(x**2)
erfc(x) below 2 and the Laplace continued fraction above."""

from krn import math
from krn._internals.operation import operation, specialize
from krn.compiler.dtypes import F16
from krn.facts.targets import Target
from krn.types import f32
from krn.types.numbers.floating import fp


@operation
def _giles[F: fp](w: F, z: F) -> F:
    """z times Giles's polynomial of w = -log((1 - y)(1 + y)) for the inverse error function of y, with z = y: the
    central polynomial in w - 2.5 below w = 5, and the tail polynomial in sqrt(w) - 3 above it."""
    shifted = w - 2.5
    root = math.sqrt(w) - 3.0
    central = math.polyval(
        shifted,
        (
            1.50140941,
            0.246640727,
            -0.00417768164,
            -0.00125372503,
            0.00021858087,
            -4.39150654e-06,
            -3.5233877e-06,
            3.43273939e-07,
            2.81022636e-08,
        ),
    )
    tail = math.polyval(
        root,
        (
            2.83297682,
            1.00167406,
            0.00943887047,
            -0.0076224613,
            0.00573950773,
            -0.00367342844,
            0.00134934322,
            0.000100950558,
            -0.000200214257,
        ),
    )
    return math.where(w < 5.0, central, tail) * z


@operation
def _erf_step[F: fp](x: F, a: F) -> F:
    """One Newton step from x toward erf(x) = a, for |a| up to one half, where erf resolves the step; a step that is
    not finite keeps x."""
    stepped = x - (math.erf(x) - a) / (1.1283791670955126 * math.exp(-x * x))
    return math.where(math.isfinite(stepped), stepped, x)


@operation
def _erfc_step[F: fp](x: F, c: F) -> F:
    """One Newton step from x >= 0 toward erfc(x) = c, taken on log(erfc), which converges from a poor estimate where a
    step on erfc does not; a step that is not finite keeps x."""
    erfc = math.erfc(x)
    stepped = x + (math.log(erfc) - math.log(c)) * erfc / (1.1283791670955126 * math.exp(-x * x))
    return math.where(math.isfinite(stepped), stepped, x)


@operation
def erfinv[F: fp](y: F) -> F:
    """The inverse error function: the x with erf(x) = y, for -1 <= y <= 1; y = 1 gives infinity, y = -1 gives minus
    infinity, and any other argument gives NaN. Giles's estimate refined by four Newton steps: on erf up to |y| = 1/2,
    and above it on the exact complement 1 - |y|, since erf cannot resolve a step near 1. Measured against scipy float64
    on y in [-0.999, 0.999] and on the tails down to 1e-6 from the edge: max relative error 1.5e-7 in float32 on
    apple_m4 and 1e-7 on neon, and 6e-16 in float64 on neon (the test bound is 1e-6)."""
    magnitude = math.abs(y)
    central = _giles(-math.log((1.0 - y) * (1.0 + y)), y)
    outer = math.abs(central)
    for _ in range(4):
        central = _erf_step(central, y)
        outer = _erfc_step(outer, 1.0 - magnitude)
    value = math.where(magnitude <= 0.5, central, math.where(y < 0.0, -outer, outer))
    return math.where(magnitude < 1.0, value, math.where(magnitude == 1.0, y * math.inf, math.nan))


@operation
def erfcinv[F: fp](y: F) -> F:
    """The inverse complementary error function: the x with erfc(x) = y, for 0 <= y <= 2; y = 0 gives infinity, y = 2
    gives minus infinity, and any other argument gives NaN. The estimate's tail variable -log(y (2 - y)) keeps it
    accurate as y approaches zero, and four Newton steps refine it: between one half and three halves it is
    erfinv(1 - y), refined on erf; outside it is erfc of the exact complement min(y, 2 - y), refined on log erfc.
    Measured against scipy float64 for y in [1e-6, 1.9]: max relative error 1.1e-7 in float32 on apple_m4 and 9e-8 on
    neon, and 7e-16 in float64 on neon (the test bound is 1e-6). Below about 1e-17 the estimate is too far off for four
    steps to recover full digits."""
    central = _giles(-math.log(y * (2.0 - y)), 1.0 - y)
    outer = math.abs(central)
    complement = math.where(y < 1.0, y, 2.0 - y)
    for _ in range(4):
        central = _erf_step(central, 1.0 - y)
        outer = _erfc_step(outer, complement)
    value = math.where(math.abs(y - 1.0) <= 0.5, central, math.where(y < 1.0, outer, -outer))
    return math.where(
        (y > 0.0) and (y < 2.0),
        value,
        math.where(y == 0.0, y * 0.0 + math.inf, math.where(y == 2.0, y * 0.0 - math.inf, math.nan)),
    )


@operation
def _erfcx_fraction[F: fp](x: F) -> F:
    """The Laplace continued fraction of erfcx for x >= 2, evaluated backwards over 80 fixed terms, divided by
    sqrt(pi); at x = inf the fraction is inf over inf, so the caller maps it to zero."""
    tail = x
    index = x * 0.0 + 80.0
    for _ in range(80):
        tail = x + index * 0.5 / tail
        index = index - 1.0
    return 0.5641895835477563 / tail


@operation
def erfcx[F: fp](x: F) -> F:
    """The scaled complementary error function exp(x**2) erfc(x): the continued fraction for x >= 2, and exp(x**2)
    times erfc(x) below, so a large negative x overflows to infinity. A NaN gives NaN. Measured on apple_m4 in float32
    against scipy float64: max relative error 6e-7 on x in [-3, 60] (the test bound is 2e-6)."""
    large = math.where(x == math.inf, 0.0, _erfcx_fraction(x))
    return math.where(x >= 2.0, large, math.exp(x * x) * math.erfc(x))


@operation
def dawsn[F: fp](x: F) -> F:
    """Dawson's integral F(x) = exp(-x**2) integral of exp(t**2) from 0 to x, odd in x: the Maclaurin series
    sum of (-1)**n 2**n x**(2n+1) / (2n+1)!! below 0.5 in magnitude, and Rybicki's method above it, a thirteen-term sum
    of exponentials at nodes spaced 0.5 apart, with the node nearest to x removed by its exponent. The step 0.25 puts
    the aliasing error exp(-(pi/0.5)**2) below double precision. Measured against mpmath over x in [-8, 8]: relative
    error 4.4e-7 in float32 on apple_m4 and 7.2e-16 in float64 on neon; the test bound is relative 2e-6, with no
    absolute floor."""
    magnitude = math.abs(x)
    x2 = x * x
    series = x
    term = x
    index = x * 0.0 + 1.0
    for _ in range(13):
        term = term * (-2.0 * x2 / (2.0 * index + 1.0))
        series = series + term
        index = index + 1.0
    n0 = 2.0 * math.floor(2.0 * magnitude + 0.5)
    offset = magnitude - n0 * 0.25
    e1 = math.exp(0.5 * offset)
    e2 = e1 * e1
    d1 = n0 + 1.0
    d2 = d1 - 2.0
    total = x * 0.0
    index = x * 0.0
    for _ in range(13):
        weight = math.exp(-(2.0 * index + 1.0) * (2.0 * index + 1.0) * 0.0625)
        total = total + weight * (e1 / d1 + 1.0 / (d2 * e1))
        d1 = d1 + 2.0
        d2 = d2 - 2.0
        e1 = e1 * e2
        index = index + 1.0
    sign = math.where(x < 0.0, x * 0.0 - 1.0, x * 0.0 + 1.0)
    rybicki = sign * 0.5641895835477563 * math.exp(-offset * offset) * total
    return math.where(magnitude < 0.5, series, rybicki)


@operation
def erfi[F: fp](x: F) -> F:
    """The imaginary error function erfi(x) = -i erf(i x) = 2 exp(x**2) dawsn(x) / sqrt(pi): odd, zero at zero, and
    infinite once exp(x**2) overflows, which is for |x| above about 9.4 in float32 and about 26.6 in float64. Measured
    against mpmath over x in [-8, 8]: relative error 2.1e-6 in float32 on apple_m4, where exp(x**2) takes the rounded
    square; float64 has its own row, erfi_wide, with relative error 7.4e-16 on neon. The test bound is relative 5e-6,
    with no absolute floor."""
    return 1.1283791670955126 * math.exp(x * x) * dawsn(x)


def erfi_wide[F: fp](x: F) -> F:
    """erfi for float64, the float64 row of erfi: exp(x**2) is corrected for the rounding of x * x by the exact residual
    of Dekker's split of x at 2**27 + 1."""
    square = x * x
    t = 134217729.0 * x
    high = t - (t - x)
    low = x - high
    residual = ((high * high - square) + 2.0 * high * low) + low * low
    return 1.1283791670955126 * math.exp(square) * (1.0 + residual) * dawsn(x)


@specialize(erfi, Target, operands=frozenset({F16}))
def _erfi_half[F: fp](x: F) -> F:
    """Half precision computed in float32 and rounded once: exp(x * x) overflows a half before erfi does."""
    return erfi(x.to(f32)).to(x.dtype)
