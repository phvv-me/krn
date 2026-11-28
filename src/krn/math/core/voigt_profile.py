from ._base import fp, math, operation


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
    """Re w(a + ib) for b >= 0 and |a + ib| >= 16, by 8 levels of Laplace's continued fraction from the innermost (see
    the module docstring)."""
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
    """The Voigt profile of scipy.special: Re w(z) / (sigma sqrt(2 pi)) with z = (x + i gamma) / (sigma sqrt(2))."""
    root_two = 1.4142135623730951
    normalization = sigma * 2.5066282746310002
    a = x / (sigma * root_two)
    b = gamma / (sigma * root_two)
    far = a * a + b * b >= 256.0
    upper = (_faddeeva_far(a, math.abs(b)) if far else _faddeeva_real(a, math.abs(b))) / normalization
    exponent = b * b - a * a
    head = sigma * 0.0 + 80.0 if exponent > 80.0 else exponent
    reflected = 2.0 * math.cos(2.0 * a * b) * math.exp(head) / normalization * math.exp(exponent - head)
    value = math.exp(-a * a) / normalization if b == 0.0 else reflected - upper if b < 0.0 else upper
    value = sigma * 0.0 if math.isinf(a) or math.isinf(b) else value
    denominator = x * x + gamma * gamma
    lorentz = x * 0.0 + math.inf if denominator == 0.0 else gamma / (3.141592653589793 * denominator)
    return lorentz if sigma == 0.0 else value
