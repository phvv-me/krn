from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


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
