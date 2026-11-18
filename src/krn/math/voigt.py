"""The Voigt profile of scipy.special, the convolution of a Gaussian and a Lorentzian, as plain krn code over the
real part of the Faddeeva function w(z) = exp(-z**2) erfc(-iz).

Its real part is Weideman's rational form with N = 32 terms (S. Weideman, SIAM J. Numer. Anal. 31 (1994)
1497-1518): w(z) = 2 p(Z) / (L - iz)**2 + 1 / (sqrt(pi) (L - iz)), with Z = (L + iz) / (L - iz),
L = sqrt(N / sqrt(2)), and p a polynomial of degree N - 1 in Z. Its 32 real coefficients are the Taylor
coefficients of p on the unit disk, found offline by a discrete Fourier transform on the unit circle from
the exact w in 50-digit arithmetic; the series reproduces w to 3e-13 relative over the upper half plane
tested. From |z| = 16 the real part is 8 levels of Laplace's continued fraction
w(z) = (i / sqrt(pi)) / (z - (1/2) / (z - 1 / (z - (3/2) / (z - ...)))), which is right to 5e-16 there, where the
rational form keeps 6e-13: in the far tail of a profile that is thousands of units of a float64. Below the real
axis w(z) = 2 exp(-z**2) - w(-z) gives the real part. Negative sigma and negative
gamma follow scipy, which continues the same function; sigma = 0 is the Lorentzian limit and gamma = 0 the
Gaussian."""

from krn import math
from krn._internals.operation import operation
from krn.types.numbers.floating import fp


@operation
def _faddeeva_real[F: fp](a: F, b: F) -> F:
    """Re w(a + ib) for b >= 0 and any real a, by Weideman's N = 32 form (see the module docstring). Measured against
    the exact w on a in [-12, 12] and b in [1e-3, 16]: 3e-13 relative in float64."""
    shift = 4.75682846001088426687 + b
    denominator = shift * shift + a * a
    qr = shift / denominator
    qi = a / denominator
    zr = (4.75682846001088426687 - b) * qr - a * qi
    zi = (4.75682846001088426687 - b) * qi + a * qr
    pr = -1.3033481245090926e-12 + a * 0.0
    pi = a * 0.0
    pr, pi = 3.741034357970915e-12 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 8.030394123342998e-12 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = -2.154362353454026e-11 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = -5.544247434751948e-11 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 1.165823850551327e-10 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 4.153742283768118e-10 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = -5.231022115795881e-10 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = -3.208015220602109e-09 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 8.12488917405019e-10 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 2.3797556704926332e-08 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 2.2930439030891307e-08 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = -1.481307891793793e-07 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = -4.184076371185529e-07 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 4.255833137355632e-07 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 4.401531731530374e-06 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 6.821031944000645e-06 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = -2.1409619201818262e-05 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = -0.00013075449254609854 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = -0.0002453298027001812 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 0.0003925913607007896 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 0.004519541105349286 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 0.019006155784845477 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 0.05730440352983719 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 0.14060716226893785 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 0.2954445107150873 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 0.5460139720639342 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 0.9019254893648 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 1.3455441692345451 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 1.8256696296324813 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 2.2635372999002676 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 2.572253408124569 + pr * zr - pi * zi, pr * zi + pi * zr
    squared_r = qr * qr - qi * qi
    squared_i = 2.0 * qr * qi
    return 2.0 * (pr * squared_r - pi * squared_i) + qr * 0.5641895835477563


@operation
def _level[F: fp](a: F, b: F, tr: F, ti: F, half: float) -> tuple[F, F]:
    """One level of the continued fraction: z - half / t for z = a + ib and t = tr + i ti. The quotient is scaled by
    the larger part of t, so a huge t does not overflow its square."""
    size = math.max(math.abs(tr), math.abs(ti))
    sr, si = tr / size, ti / size
    squared = (sr * sr + si * si) * size
    return a - half * sr / squared, b + half * si / squared


@operation
def _inverse_imaginary[F: fp](tr: F, ti: F) -> F:
    """Re (i / (sqrt(pi) t)) for t = tr + i ti, which is ti / (sqrt(pi) |t|**2), scaled as `_level` scales."""
    size = math.max(math.abs(tr), math.abs(ti))
    sr, si = tr / size, ti / size
    return si / (sr * sr + si * si) / size * 0.5641895835477563


@operation
def _faddeeva_far[F: fp](a: F, b: F) -> F:
    """Re w(a + ib) for b >= 0 and |a + ib| >= 16, by 8 levels of Laplace's continued fraction from the innermost
    (see the module docstring). Measured against the exact w over 1,500 seeded points of the upper half plane
    from |z| = 16 to 1e16: 5e-16 relative in float64."""
    tr, ti = _level(a, b, a, b, 4.0)
    tr, ti = _level(a, b, tr, ti, 3.5)
    tr, ti = _level(a, b, tr, ti, 3.0)
    tr, ti = _level(a, b, tr, ti, 2.5)
    tr, ti = _level(a, b, tr, ti, 2.0)
    tr, ti = _level(a, b, tr, ti, 1.5)
    tr, ti = _level(a, b, tr, ti, 1.0)
    tr, ti = _level(a, b, tr, ti, 0.5)
    return _inverse_imaginary(tr, ti)


@operation
def voigt_profile[F: fp](x: F, sigma: F, gamma: F) -> F:
    """The Voigt profile of scipy.special: Re w(z) / (sigma sqrt(2 pi)) with z = (x + i gamma) / (sigma sqrt(2)).
    Gamma is the Lorentzian half-width and sigma the Gaussian standard deviation; a zero sigma gives the Lorentzian
    gamma / (pi (x**2 + gamma**2)) (infinity at x = gamma = 0), and infinite x or gamma gives zero. Measured against
    scipy float64 on a seeded grid (x in [-12, 12], |sigma| in [0.1, 2.8], gamma in [0, 4]): float64 on neon has
    relative error 1.9e-9 where the value exceeds 1e-6, 1.5e-11 above 1e-3 and 6.8e-14 above 0.1, with absolute error
    7e-14; float32 on apple_m4 and neon has 4.5e-4 above 1e-6 and 1.5e-5 above 1e-3 for positive sigma, and up to
    2.7e-3 relative for negative sigma down to -0.02 with gamma up to 5 (the grid of the test). That error is float32
    rounding of the phase 2ab inside cos(2ab), about 1e-4 absolute where |2ab| is near 900, not overflow. The float32
    result is infinite only where scipy's value lies beyond the float32 range. Where |x + i gamma| is 16 sigma sqrt(2)
    or more the continued fraction takes over, and the tail is right to a few units of the type."""
    root_two = 1.4142135623730951
    normalization = sigma * 2.5066282746310002
    a = x / (sigma * root_two)
    b = gamma / (sigma * root_two)
    far = a * a + b * b >= 256.0
    upper = math.where(far, _faddeeva_far(a, math.abs(b)), _faddeeva_real(a, math.abs(b))) / normalization
    exponent = b * b - a * a
    head = math.where(exponent > 80.0, sigma * 0.0 + 80.0, exponent)
    reflected = 2.0 * math.cos(2.0 * a * b) * math.exp(head) / normalization * math.exp(exponent - head)
    value = math.where(b == 0.0, math.exp(-a * a) / normalization, math.where(b < 0.0, reflected - upper, upper))
    value = math.where(math.isinf(a) or math.isinf(b), sigma * 0.0, value)
    denominator = x * x + gamma * gamma
    lorentz = math.where(denominator == 0.0, x * 0.0 + math.inf, gamma / (3.141592653589793 * denominator))
    return math.where(sigma == 0.0, lorentz, value)
