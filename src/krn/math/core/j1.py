from ... import math
from ..._internals.forms import RealVersioned
from ..._internals.operation import operation
from ...facts.targets import Apple
from ...frontend.kernel import kernel
from ...types.numbers.floating import f32, fp
from ._hankel_pq import _hankel_pq
from ._miller_j01 import _miller_j01

SERIES_END = 3.0
ZEROS_END = 8.0
MILLER_END = 30.0
APPROX_SPLIT = 2.0
INV_ROOT_PI = 0.5641895835477563
ROOT_HALF = 0.7071067811865476
Z1_HEAD = 14.681970596313477
Z1_TAIL = 4.581041669471978e-08
Z2_HEAD = 49.21845626831055
Z2_TAIL = 5.3384056795267086e-08
ZEROS_SERIES = (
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
)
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
    """J1(x) by its power series, for x up to SERIES_END, where the alternating terms cost about one digit: the term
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
    """J1(x) for x up to ZEROS_END, exact next to its zeros 0, 3.8317 and 7.0156: J1 = x (z - Z1)(z - Z2) G(z) /
    (z + 4) with z = x**2.

    Z1 and Z2 are the squares of the 2 zeros past 0, each written as a head of 24 bits, whose difference from z is
    exact, and a tail; the rounding of x * x is carried as `lost`. ZEROS_SERIES is the Chebyshev series of degree 14 of
    G(z) = (z + 4) J1(sqrt z) / (sqrt z (z - Z1)(z - Z2)) on [0, 64], computed at 40 digits, within 1e-15 of G."""
    z = x * x
    lost = math.fma(x, x, -z)
    factors = ((z - Z1_HEAD) - Z1_TAIL + lost) * ((z - Z2_HEAD) - Z2_TAIL + lost)
    return x * factors * math.cheb((z - 32.0) / 32.0, ZEROS_SERIES) / (z + 4.0)


@kernel
def _j1_miller[F: fp](x: F) -> F:
    """J1(x) between ZEROS_END and MILLER_END, by Miller's backward recurrence."""
    _, value = _miller_j01(x)
    return value


@kernel
def _j1_hankel[F: fp](x: F) -> F:
    """J1(x) past MILLER_END by Hankel's expansion: sqrt(2 / (pi x)) (P cos(x - 3 pi/4) - Q sin(x - 3 pi/4)).

    The cosine and the sine of x - 3 pi/4 are (sin x - cos x) / sqrt 2 and -(sin x + cos x) / sqrt 2, so the phase is
    never subtracted from a large x, which would round it away; INV_ROOT_PI is sqrt(2 / pi) / sqrt 2."""
    p, q = _hankel_pq(x, x * 0.0 + 4.0)
    return INV_ROOT_PI / math.sqrt(x) * ((q - p) * math.cos(x) + (p + q) * math.sin(x))


@RealVersioned
@operation
def j1[F: fp](x: F) -> F:
    """The Bessel function of the first kind J1 (scipy j1): odd, zero at zero, NaN at infinity.

    One of 4 forms by the size of x, each computed only where it applies: the power series, the form with the zeros
    factored out, Miller's recurrence, and Hankel's expansion. Measured on apple_m4 over uniform float32 operands:
    absolute error 1.3e-7 on [0, 2], 1.6e-7 on (2, 4], 9.7e-8 on (4, 8], 1.5e-7 on (8, 30], 3.0e-8 on (30, 300], and
    1.4e-9 to 1e-8 past 300.
    """
    size = math.abs(x)
    value = (
        _j1_series(size)
        if size <= SERIES_END
        else _j1_zeros(size)
        if size <= ZEROS_END
        else _j1_miller(size)
        if size <= MILLER_END
        else _j1_hankel(size)
    )
    return math.copysign(1.0, x) * math.where(size == math.inf, math.nan, value)


@j1.on(Apple, method="approx")
def _(x: f32):
    """The approximate J1 of an f32 on an Apple GPU: one polynomial or one wave, no series.

    The form is that of Cephes's single precision j1f, with coefficients fitted again in float32: up to APPROX_SPLIT,
    x NEAR_TERMS(x**2); past it MODULUS(q) sqrt(q) cos(|x| - 3 pi/4 + lag) with q = 1/|x| and lag = q PHASE(q**2),
    which is below 0.18, times the sign of x. The cosine is expanded into cos(|x|) and sin(|x|) times the short
    series of the lag, so the phase is never added to a large x, and the amplitude takes rsqrt(|x|), since 1/|x| is
    subnormal at 2**127 and an Apple GPU reads that as 0."""
    size = math.abs(x)
    near = x * math.poly(x * x, NEAR_TERMS)
    large = math.fmax(size, APPROX_SPLIT)
    inverse = 1.0 / large
    lag = inverse * math.poly(inverse * inverse, PHASE)
    square = lag * lag
    c, s = math.cos(size), math.sin(size)
    even = 1.0 - square * (0.5 - square * (1.0 / 24.0 - square / 720.0))
    odd = lag * (1.0 - square * (1.0 / 6.0 - square / 120.0))
    wave = (s - c) * even + (s + c) * odd
    far = math.copysign(ROOT_HALF, x) * (math.rsqrt(large) * math.poly(inverse, MODULUS) * wave)
    return near if size <= APPROX_SPLIT else (far if size == size else size)
