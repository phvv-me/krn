"""The normal distribution functions and the logistic and logit functions of scipy.special, as plain krn code over
erfc, erfcx, erfcinv and softplus. ndtr is 0.5 erfc(-x / sqrt 2); log_ndtr uses erfcx below zero, so its tail stays
finite where ndtr underflows; ndtri is -sqrt 2 erfcinv(2 p), and ndtri_exp composes it with exp."""

from krn import math
from krn._internals.forms import Unary
from krn._internals.operation import operation
from krn.types.numbers.floating import fp


@operation
def _erfc_corrected[F: fp](t: F, splitter: float, error: float) -> F:
    """erfc(t / sqrt 2), with the rounding of its argument z = t * 0.7071067811865476 corrected where z exceeds one.

    The exact argument is z + d, where d is the rounding of that product, computed exactly by Dekker's product of
    Veltkamp's splits of t and of the constant (`splitter` is 2**s + 1 for the significand of F), plus t * error, the
    rounding of the constant. Where erfc(z) is nonzero, erfc(z + d) is erfc(z) (1 - (2 z + 1 / z) d) to first order."""
    z = t * 0.7071067811865476
    erfc_z = math.erfc(z)
    scaled = splitter * t
    t_high = scaled - (scaled - t)
    t_low = t - t_high
    scaled_c = splitter * 0.7071067811865476
    c_high = scaled_c - (scaled_c - 0.7071067811865476)
    c_low = 0.7071067811865476 - c_high
    product_error = ((t_high * c_high - z) + t_high * c_low + t_low * c_high) + t_low * c_low
    d = product_error + t * error
    return math.where(z > 1.0 and erfc_z > 0.0, erfc_z * (1.0 - (2.0 * z + 1.0 / z) * d), erfc_z)


@Unary
@operation
def ndtr[F: fp](x: F) -> F:
    """The standard normal cumulative distribution function Phi(x) = erfc(-x / sqrt 2) / 2; NaN gives NaN. Measured on
    apple_m4 in float32 against scipy float64: max relative error 2e-7 on x in [-9, 9] (the test bound is 1e-5)."""
    return 0.5 * _erfc_corrected(-x, 4097.0, 1.2101617104478969e-08)


@Unary
@operation
def ndtri[F: fp](p: F) -> F:
    """The inverse of ndtr: the x with Phi(x) = p, for 0 <= p <= 1; p = 0 gives minus infinity, p = 1 gives infinity,
    and any other argument gives NaN. It is -sqrt(2) erfcinv(2 p). Measured on apple_m4 in float32 against scipy
    float64: max relative error 3e-7 over p in [1e-7, 1 - 1e-7] (the test asserts 1e-6 relative, with an absolute floor
    of 1e-6)."""
    return -1.4142135623730951 * math.erfcinv(2.0 * p)


@operation
def _log_ndtr[F: fp](x: F, splitter: float, error: float) -> F:
    """log_ndtr with the splitter and the constant's rounding of the type (see `_erfc_corrected`). erfcx is insensitive
    to the rounding of its argument, so only the upper branch's erfc needs the correction."""
    lower = math.log(0.5 * math.erfcx(-x * 0.7071067811865476)) - 0.5 * x * x
    upper = math.log1p(-0.5 * _erfc_corrected(x, splitter, error))
    return math.where(x < 0.0, lower, upper)


@Unary
@operation
def log_ndtr[F: fp](x: F) -> F:
    """The natural log of ndtr, finite far into the lower tail: below zero it is log(erfcx(-x / sqrt 2) / 2) - x**2 / 2,
    and above zero log1p(-erfc(x / sqrt 2) / 2). Measured on apple_m4 in float32 against scipy float64: max relative
    error 3e-7 on x in [-40, 40] (the test asserts 2e-5 relative, with an absolute floor of 1e-6)."""
    return _log_ndtr(x, 4097.0, 1.2101617104478969e-08)


@Unary
@operation
def ndtri_exp[F: fp](y: F) -> F:
    """The inverse of log_ndtr: ndtri(exp(y)) for y <= 0, and minus infinity at minus infinity. Below minus eight exp
    underflows, so four Newton steps on log_ndtr from -sqrt(-2y) are used there, with the slope phi / Phi equal to
    1.2533 erfcx(-x / sqrt 2). Above log(1/2) the complement -expm1(y) carries the digits, and ndtri is odd about one
    half. Measured on apple_m4 in float32 against scipy float64: max relative error 2.1e-5 over y in [-20, -1e-6] (the
    test asserts 5e-5 relative, with an absolute floor of 1e-6)."""
    x = -math.sqrt(-2.0 * y)
    for _ in range(4):
        x = x - (math.log_ndtr(x) - y) * 1.2533141373155001 * math.erfcx(-x * 0.7071067811865476)
    lower = math.where((y < -8.0) and (y > -math.inf), x, math.ndtri(math.exp(y)))
    return math.where(y < -0.6931471805599453, lower, -math.ndtri(-math.expm1(y)))


@Unary
@operation
def logit[F: fp](p: F) -> F:
    """log(p / (1 - p)), the inverse of expit: minus infinity at zero, infinity at one, NaN outside [0, 1]. Each side
    of one half is a log1p of a ratio, so the value keeps its digits near zero. Measured on apple_m4 in float32 against
    scipy float64: max relative error 2.1e-7 on [0, 1] (the test asserts 5e-7 relative, with an absolute floor of
    1e-6)."""
    return math.where(p < 0.5, -math.log1p((1.0 - 2.0 * p) / p), math.log1p((2.0 * p - 1.0) / (1.0 - p)))


@Unary
@operation
def expit[F: fp](x: F) -> F:
    """The logistic function 1 / (1 + exp(-x)), the inverse of logit; it is 0 and 1 in the far tails. Measured on
    apple_m4 in float32 against scipy float64: max relative error 1.6e-7 (the test bound is 5e-7)."""
    positive = 1.0 / (1.0 + math.exp(-x))
    negative = math.exp(x) / (1.0 + math.exp(x))  # no sum of 1 and a large term, which would round away digits
    return math.where(x < 0.0, negative, positive)


@Unary
@operation
def log_expit[F: fp](x: F) -> F:
    """log(expit(x)) = -softplus(-x), finite for every finite x, so the far lower tail keeps its digits. Measured on
    apple_m4 in float32 against scipy float64: max relative error 1.8e-7 (the test asserts 5e-7 relative, with an
    absolute floor of 1e-6)."""
    return -math.softplus(-x)


@operation
def _owens_integrand[F: fp](h: F, t: F) -> F:
    """exp(-h**2 (1 + t**2) / 2) / (1 + t**2), the integrand of Owen's T at the point t."""
    return math.exp(-0.5 * h * h * (1.0 + t * t)) / (1.0 + t * t)


@operation
def _owens_pair[F: fp](h: F, a: F, node: float, weight: float) -> F:
    """The weighted integrand at the two points of [0, a] that a symmetric pair of Gauss-Legendre nodes +-node on
    [-1, 1] maps to."""
    return weight * (_owens_integrand(h, a * (0.5 - 0.5 * node)) + _owens_integrand(h, a * (0.5 + 0.5 * node)))


@operation
def _owens_quadrature[F: fp](h: F, a: F) -> F:
    """(1 / (2 pi)) integral of exp(-h**2 (1 + t**2) / 2) / (1 + t**2) over [0, a] for 0 <= a <= 1, by 24-point
    Gauss-Legendre quadrature: the integrand is analytic on the interval, and the rule reaches double precision."""
    total = (
        _owens_pair(h, a, 0.9951872199970213, 0.0123412297999872)
        + _owens_pair(h, a, 0.9747285559713095, 0.028531388628933663)
        + _owens_pair(h, a, 0.9382745520027328, 0.04427743881741981)
        + _owens_pair(h, a, 0.8864155270044011, 0.05929858491543678)
        + _owens_pair(h, a, 0.820001985973903, 0.0733464814110803)
        + _owens_pair(h, a, 0.7401241915785544, 0.08619016153195327)
        + _owens_pair(h, a, 0.6480936519369755, 0.09761865210411388)
        + _owens_pair(h, a, 0.5454214713888396, 0.10744427011596563)
        + _owens_pair(h, a, 0.4337935076260451, 0.1155056680537256)
        + _owens_pair(h, a, 0.3150426796961634, 0.12167047292780339)
        + _owens_pair(h, a, 0.1911188674736163, 0.1258374563468283)
        + _owens_pair(h, a, 0.06405689286260563, 0.12793819534675216)
    )
    return total * a * 0.5 * 0.15915494309189535


@operation
def owens_t[F: fp](h: F, a: F) -> F:
    """Owen's T function T(h, a) = (1 / (2 pi)) integral from 0 to a of exp(-h**2 (1 + t**2) / 2) / (1 + t**2),
    even in h and odd in a. For |a| above one, Owen's identity
    T(h, a) = Phi(h) Phi(-a h) / 2 + Phi(a h) Phi(-h) / 2 - T(a h, 1/a)
    reduces it to |a| <= 1, and the tails keep their digits because Phi(-x) is taken directly. Computed by 24-point
    Gauss-Legendre quadrature, within about 1e-15 relative of mpmath in float64 at the test points; NaN propagates.
    Measured on apple_m4 and neon in float32 against scipy float64 over h in [-6, 6] and a in [-3, 3]: relative error
    9e-7 where |T| is at least 1e-6, and absolute error 6e-8 over the grid; the test bound is relative 3e-5 with an
    absolute floor of 1e-6 on the reference."""
    magnitude = math.abs(a)
    height = math.abs(h)
    inside = _owens_quadrature(height, math.where(magnitude > 1.0, magnitude * 0.0 + 1.0, magnitude))
    scaled = magnitude * height
    cdf_h, tail_h = math.ndtr(height), math.ndtr(-height)
    cdf_ah, tail_ah = math.ndtr(scaled), math.ndtr(-scaled)
    outside = (
        0.5 * cdf_h * tail_ah
        + 0.5 * cdf_ah * tail_h
        - _owens_quadrature(scaled, math.where(magnitude > 1.0, 1.0 / magnitude, magnitude * 0.0))
    )
    value = math.where(magnitude > 1.0, outside, inside)
    sign = math.where(a < 0.0, a * 0.0 - 1.0, a * 0.0 + 1.0)
    return sign * value
