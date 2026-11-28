from ... import math
from ..._internals.forms import RealVersioned
from ..._internals.operation import operation
from ...facts.targets import Apple
from ...frontend.kernel import kernel
from ...types.numbers.floating import f32, fp
from ._hankel_pq import _hankel_pq
from ._miller_j01 import _miller_j01

# the approximate f32 version, fitted against scipy's float64 J1, Y1 and their modulus and phase, lowest power first
SPLIT = 2.0
THREE_QUARTER_PI = 2.356194490192345
NEAR_TERMS = (
    0.4999999403953552,
    -0.06249970942735672,
    0.0026037581264972687,
    -5.401840098784305e-05,
    6.185597385410802e-07,
)
MODULUS = (
    0.7978845238685608,
    6.016316092427587e-06,
    0.14930360019207,
    0.005880303680896759,
    -0.21287178993225098,
    0.3218197226524353,
    -0.2404201328754425,
    0.07611599564552307,
)
PHASE = (
    0.3749953806400299,
    -0.16313128173351288,
    0.3208698034286499,
    -1.0099490880966187,
    2.446850299835205,
    -2.71946382522583,
)


@kernel
def _j1_series[F: fp](x: F) -> F:
    """J1(x) by its power series, for 0 at most x at most 3, where the alternating terms cost about one digit: the term
    ratio is -(x**2/4) over k (k + 1). Kept below 3 for the same reason as _j0_series, since y1 has a zero at 2.197."""
    quarter = x * x * 0.25
    term = x * 0.0 + 1.0
    total = x * 0.0 + 1.0
    for k in range(1, 25):
        term = term * (-quarter / (k * (k + 1)))
        total = total + term
    return x * 0.5 * total


@kernel
def _j1_zeros[F: fp](x: F) -> F:
    """J1(x) for 0 at most x at most 8, with its zeros at 0, 3.8317 and 7.0156 factored out exactly: J1 = x (z - Z1)
    (z - Z2) R(z) with z = x**2, and R(z) = G(z) / (z + 4) for a Chebyshev series G of degree 14 on [0, 64], which is
    accurate to about 1e-15. The rounding of x * x is carried as zerr, and each zero is split into a head with 24
    bits, whose difference from z is exact, and a tail, so the factors stay exact next to the zeros."""
    z = x * x
    zerr = math.fma(x, x, -z)
    near = ((z - 14.681970596313477) - 4.581041669471978e-08 + zerr) * (
        (z - 49.21845626831055) - 5.3384056795267086e-08 + zerr
    )
    g = math.chebval(
        (z - 32.0) / 32.0,
        (
            0.005057361100911018,
            -0.0009212519137141432,
            -0.002132171389565081,
            0.0008844301444316549,
            -0.00017166730004163482,
            2.0778811604317464e-05,
            -1.7575532204511315e-06,
            1.1081247418784513e-07,
            -5.435648523744599e-09,
            2.1396386455155052e-10,
            -6.920345271987246e-12,
            1.8739842272474174e-13,
            -4.314284548888241e-15,
            8.552731121040337e-17,
            -1.4759119010154299e-18,
        ),
    )
    return x * near * g / (z + 4.0)


@RealVersioned
@operation
def j1[F: fp](x: F) -> F:
    """The Bessel function of the first kind J1 (scipy j1): odd, zero at zero, NaN at infinity.

    Accurate at large whole x, where the phase x - 3 pi/4 is never rounded.

    Approximate, measured on apple_m4 over uniform float32 operands: absolute error 1.3e-7 on [0, 2], 1.6e-7 on (2, 4],
    9.7e-8 on (4, 8], 1.5e-7 on (8, 30], 3.0e-8 on (30, 300], and 1.4e-9 to 1e-8 beyond 300 (the test bounds are 1e-6,
    5e-6 and 5e-5 there). Its zeros at 3.8317 and 7.0156 are factored out exactly, so the integer operand 7 is 2.6 units
    of the last place on the i32 cell.
    """
    ax = math.abs(x)
    series = _j1_series(math.where(ax <= 3.0, ax, 3.0))
    near = _j1_zeros(math.where(ax <= 8.0, ax, 8.0))
    _, miller = _miller_j01(ax)
    p, q = _hankel_pq(ax, ax * 0.0 + 4.0)
    hankel = 0.5641895835477563 / math.sqrt(ax) * ((q - p) * math.cos(ax) + (p + q) * math.sin(ax))
    value = math.where(
        ax == math.inf,
        math.nan,
        math.where(ax <= 3.0, series, math.where(ax <= 8.0, near, math.where(ax <= 30.0, miller, hankel))),
    )
    return math.copysign(1.0, x) * value


@j1.on(Apple, method="approx")
def _(x: f32):
    """The approximate J1 of an f32 on an Apple GPU: one polynomial or one cosine, no series.

    x NEAR_TERMS(x**2) up to SPLIT; past it MODULUS(q) sqrt(q) cos(|x| - 3 pi/4 + q PHASE(q**2)) with q = 1/|x|, times
    the sign of x, Cephes's plan. Within 2.9e-7 of the value on [0, 50] in a float32 simulation."""
    size = math.abs(x)
    near = x * math.polyval(x * x, NEAR_TERMS)
    inverse = 1.0 / math.fmax(size, SPLIT)
    turn = inverse * math.polyval(inverse * inverse, PHASE) - THREE_QUARTER_PI
    far = math.copysign(1.0, x) * (math.sqrt(inverse) * math.polyval(inverse, MODULUS) * math.cos(size + turn))
    return near if size <= SPLIT else (far if size == size else size)
