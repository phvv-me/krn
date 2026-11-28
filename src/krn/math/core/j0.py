from ... import math
from ..._internals.forms import RealVersioned
from ..._internals.operation import operation
from ...facts.targets import Apple
from ...frontend.kernel import kernel
from ...types.numbers.floating import f32, fp
from ._hankel_pq import _hankel_pq
from ._miller_j01 import _miller_j01

SERIES_END = 2.0
ZEROS_END = 8.0
MILLER_END = 30.0
INV_ROOT_PI = 0.5641895835477563
ROOT_HALF = 0.7071067811865476
Z1 = 5.783185962946784
Z1_HEAD = 5.783185958862305
Z1_TAIL = 4.084479833675995e-09
Z2_HEAD = 30.471261978149414
Z2_TAIL = 3.655126723365782e-07
ZEROS_SERIES = (
    0.029717771789812945,
    -0.016762078625468028,
    -0.013385722508776303,
    0.008118529155052245,
    -0.0019651247140134638,
    0.0002821130444124731,
    -2.7513450125655637e-05,
    1.9620923710056126e-06,
    -1.0732170791265363e-07,
    4.658567700847222e-09,
    -1.6467165003782645e-10,
    4.837437004150261e-12,
    -1.2006168997988113e-13,
    2.5522831015505834e-15,
    -4.7011841798928294e-17,
)
NEAR_TERMS = (
    -0.17291507124900818,
    0.013329138047993183,
    -0.00039697031024843454,
    6.391345323208952e-06,
    -6.099608640397491e-08,
)
MODULUS = (
    0.7978845834732056,
    -3.1313063573179534e-06,
    -0.04970236122608185,
    -0.003445070469751954,
    0.1190425232052803,
    -0.21229572594165802,
    0.18316535651683807,
    -0.06643597036600113,
)
PHASE = (
    -0.12499671429395676,
    0.064437136054039,
    -0.1732034832239151,
    0.6240969300270081,
    -1.5896058082580566,
    1.8052531480789185,
)


@kernel
def _j0_series[F: fp](x: F) -> F:
    """J0(x) by its power series, for x up to SERIES_END, where the alternating terms cost about one digit: the term
    ratio is -(x**2/4) over k**2. Below 2 it is closer to the last digit than the zero factored form, which matters
    for y0, whose zero at 0.89 magnifies the error of J0 there."""
    quarter = x * x * 0.25
    term = x * 0.0 + 1.0
    total = x * 0.0 + 1.0
    for k in range(1, 25):
        term = term * (-quarter / (k * k))
        total = total + term
    return total


@kernel
def _j0_zeros[F: fp](x: F) -> F:
    """J0(x) for x up to ZEROS_END, exact next to its zeros 2.4048 and 5.5201: J0 = (z - Z1)(z - Z2) G(z) / (z + 4)
    with z = x**2.

    Z1 and Z2 are the squares of the 2 zeros, each written as a head of 24 bits, whose difference from z is exact, and
    a tail; the rounding of x * x is carried as `lost`. ZEROS_SERIES is the Chebyshev series of degree 14 of
    G(z) = (z + 4) J0(sqrt z) / ((z - Z1)(z - Z2)) on [0, 64], computed at 40 digits, within 1e-15 of G."""
    z = x * x
    lost = math.fma(x, x, -z)
    factors = ((z - Z1_HEAD) - Z1_TAIL + lost) * ((z - Z2_HEAD) - Z2_TAIL + lost)
    return factors * math.cheb((z - 32.0) / 32.0, ZEROS_SERIES) / (z + 4.0)


@kernel
def _j0_miller[F: fp](x: F) -> F:
    """J0(x) between ZEROS_END and MILLER_END, by Miller's backward recurrence."""
    value, _ = _miller_j01(x)
    return value


@kernel
def _j0_hankel[F: fp](x: F) -> F:
    """J0(x) past MILLER_END by Hankel's expansion: sqrt(2 / (pi x)) (P cos(x - pi/4) - Q sin(x - pi/4)).

    The cosine and the sine of x - pi/4 are (cos x + sin x) / sqrt 2 and (sin x - cos x) / sqrt 2, so the phase is
    never subtracted from a large x, which would round it away; INV_ROOT_PI is sqrt(2 / pi) / sqrt 2."""
    p, q = _hankel_pq(x, x * 0.0)
    return INV_ROOT_PI / math.sqrt(x) * ((p + q) * math.cos(x) + (p - q) * math.sin(x))


@RealVersioned
@operation
def j0[F: fp](x: F) -> F:
    """The Bessel function of the first kind J0 (scipy j0): even, one at zero, NaN at infinity.

    One of 4 forms by the size of x, each computed only where it applies: the power series, the form with the zeros
    factored out, Miller's recurrence, and Hankel's expansion. Measured on apple_m4 over uniform float32 operands:
    absolute error 1.2e-7 on [0, 2], 9e-8 on (2, 8], 1.6e-7 on (8, 30], 3.6e-8 on (30, 300], and 1.3e-9 to 1e-8
    past 300.
    """
    size = math.abs(x)
    value = (
        _j0_series(size)
        if size <= SERIES_END
        else _j0_zeros(size)
        if size <= ZEROS_END
        else _j0_miller(size)
        if size <= MILLER_END
        else _j0_hankel(size)
    )
    return math.where(size == math.inf, math.nan, value)


@j0.on(Apple, method="approx")
def _(x: f32):
    """The approximate J0 of an f32 on an Apple GPU: one polynomial or one wave, no series.

    The form is that of Cephes's single precision j0f, with coefficients fitted again in float32: up to SERIES_END,
    (z - Z1) NEAR_TERMS(z) with z = x**2; past it MODULUS(q) sqrt(q) cos(x - pi/4 + lag) with q = 1/x and
    lag = q PHASE(q**2), which is below 0.06. The cosine is expanded into cos(x) and sin(x) times the short series of
    the lag, so the phase is never added to a large x, and the amplitude takes rsqrt(x), since 1/x is subnormal at
    2**127 and an Apple GPU reads that as 0. Measured on apple_m4 against SciPy: within 4.6e-7 of the value on
    [0, 50], 3e-8 on (50, 1e4] and 4e-11 from 2**24 to 2**60."""
    size = math.abs(x)
    z = size * size
    near = (z - Z1) * math.poly(z, NEAR_TERMS)
    large = math.fmax(size, SERIES_END)
    inverse = 1.0 / large
    lag = inverse * math.poly(inverse * inverse, PHASE)
    square = lag * lag
    c, s = math.cos(size), math.sin(size)
    wave = (c + s) * (1.0 - square * (0.5 - square / 24.0)) - (s - c) * lag * (1.0 - square / 6.0)
    far = math.rsqrt(large) * math.poly(inverse, MODULUS) * ROOT_HALF * wave
    return near if size <= SERIES_END else (far if size == size else size)
