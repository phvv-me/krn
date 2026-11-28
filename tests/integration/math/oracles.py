"""What each function of `krn.math` should give: mpmath at 40 digits where it has the function or `builders` writes its
definition, else SciPy or NumPy.

A reference takes the operands a cell passes and gives the exact values as mpmath numbers, so one comparison serves
every float and complex type. mpmath is exact enough for an `f64` cell; a SciPy or NumPy reference is float64, which
is exact enough for the types below `f64` and marks an `f64` cell as measured against its own precision. An integer
cell is computed by NumPy in the type itself, since an integer wraps at its width.
"""

import inspect
import math
import warnings
from collections.abc import Callable, Iterator
from contextlib import suppress
from dataclasses import dataclass
from fractions import Fraction
from functools import cache, cached_property

import ml_dtypes
import mpmath
import mpmath.libmp
import numpy as np
import scipy.special

from ...helpers import narrow_grid
from ...helpers.exact_grid import ceil_to, floor_to, step
from . import builders
from .cells import paired
from .constants import FLOATS, NARROW, PARTS, RATIONALS, VERSION

mpmath.mp.dps = 40
# the modules whose functions a reference's digest reads the source of: this one, and those that hold references
WRITTEN = (__name__, builders.__name__, narrow_grid.__name__)
MP = mpmath.mp
type Exact = mpmath.mpf | mpmath.mpc
type Computed = Exact | np.ndarray | np.generic | float | int | tuple[Exact, ...] | tuple[np.ndarray, ...]


def _real(value: Exact) -> Exact:
    """A value of a real function: a complex result of mpmath means the operand is outside the domain, which is NaN."""
    if isinstance(value, mpmath.mpc):
        return mpmath.mpf(value.real) if value.imag == 0 else mpmath.mpf("nan")
    return value


def _ieee_remainder(x: Exact, y: Exact) -> Exact:
    return x - y * mpmath.nint(x / y)


def _truncated_remainder(x: Exact, y: Exact) -> Exact:
    quotient = x / y
    return x - y * (mpmath.floor(quotient) if quotient >= 0 else mpmath.ceil(quotient))


def _sinc(x: Exact) -> Exact:
    return mpmath.mpf(1) if x == 0 else mpmath.sinpi(x) / (mpmath.pi * x)


def _real_cube_root(x: Exact) -> Exact:
    """The real cube root, where mpmath's is the principal complex one for a negative x."""
    return -mpmath.cbrt(-x) if x < 0 else mpmath.cbrt(x)


def _length(*parts: Exact) -> Exact:
    """The length of a vector of parts, where an infinite part gives infinity whatever the others are (C99 hypot)."""
    if any(mpmath.isinf(part) for part in parts):
        return mpmath.mpf("inf")
    return mpmath.sqrt(sum(part * part for part in parts))


def _third_or_fourth(x: Exact, n: Exact, fourth: bool) -> Exact:
    """The Chebyshev polynomial of the third kind, or of the fourth, of a whole order n at x.

    It is evaluated by the recurrence the 4 kinds share: the closed forms in half angles are 0/0 at an end of the
    interval and complex outside it."""
    if n != int(n) or n < 0:
        return mpmath.mpf("nan")
    before, value = mpmath.mpf(1), 2 * x + (1 if fourth else -1)
    if n == 0:
        return before
    for _ in range(int(n) - 1):
        before, value = value, 2 * x * value - before
    return value


def _scaled_first(order: int) -> Callable[[Exact], Exact]:
    return lambda x: mpmath.besseli(order, x) * mpmath.exp(-abs(x))


def _remainder_and_quotient(x: Exact, y: Exact) -> tuple[Exact, Exact]:
    """The IEEE remainder of x by y, and the sign and the last 3 bits of the whole quotient, as C's remquo gives."""
    quotient = mpmath.nint(x / y)
    kept = int(abs(quotient)) % 8
    return x - y * quotient, mpmath.mpf(-kept if quotient < 0 else kept)


def _positive_difference(x: Exact, y: Exact) -> Exact:
    if mpmath.isnan(x) or mpmath.isnan(y):
        return mpmath.mpf("nan")
    return x - y if x > y else mpmath.mpf(0)


def _kl_div(x: Exact, y: Exact) -> Exact:
    """x log(x / y) - x + y for positive x and y, y where x is zero and y is not negative, and infinity elsewhere,
    as scipy.special.kl_div defines it."""
    if mpmath.isnan(x) or mpmath.isnan(y):
        return mpmath.nan
    if x > 0 and y > 0:
        return x * mpmath.log(x / y) - x + y
    return y if x == 0 and y >= 0 else mpmath.inf


def _spacing(x: np.ndarray) -> np.ndarray:
    """The gap from each value to the next one away from zero, signed as the value: `np.spacing` in float32 and
    float64. NumPy's float16 `spacing` of a negative value returns the gap toward zero with a plus sign, so the gap
    is taken from `nextafter` in every type."""
    away = np.copysign(x.dtype.type(np.inf), x)
    return np.array([_lifted(item) for item in np.nextafter(x, away) - x], object)


def _airy(x: Exact) -> tuple[Exact, ...]:
    """Ai, its derivative, Bi and its derivative: SciPy's float64 is 73 to 128 units off near 2, where krn agrees with
    mpmath."""
    return mpmath.airyai(x), mpmath.airyai(x, derivative=1), mpmath.airybi(x), mpmath.airybi(x, derivative=1)


def _airye(x: Exact) -> tuple[Exact, ...]:
    """The scaled Airy functions: Ai and its derivative times exp(zeta), Bi and its derivative times exp(-zeta),
    with zeta = 2/3 x**1.5, for x at least 0. Below zero zeta is imaginary and the scale has size one, so the
    values are the unscaled ones, which is what krn returns; SciPy gives a NaN for the first 2 there."""
    values = _airy(x)
    if x < 0:
        return values
    grown = mpmath.exp(mpmath.mpf(2) / 3 * x * mpmath.sqrt(x))
    return values[0] * grown, values[1] * grown, values[2] / grown, values[3] / grown


def _log_ndtr(x: Exact) -> Exact:
    """The logarithm of the normal distribution function: above zero from the upper tail, which 40 digits still hold
    where the function itself rounds to one."""
    return mpmath.log1p(-mpmath.ncdf(-x)) if x > 0 else mpmath.log(mpmath.ncdf(x))


def _owens_t(h: Exact, a: Exact) -> Exact:
    """Owen's T: the integral of exp(-h**2 (1 + u**2) / 2) / (1 + u**2) over u from 0 to a, over 2 pi."""
    return mpmath.quad(lambda u: mpmath.exp(-h * h * (1 + u * u) / 2) / (1 + u * u), [0, a]) / (2 * mpmath.pi)


def _hermitenorm(n: Exact, x: Exact, **options: int) -> Exact:
    """He_n(x): by its recurrence where n is a whole number of at least 0, which is exact at a whole root (He_2(1) is
    0, where the formula through sqrt(2) gives 1e-41), and by the physicists' polynomial elsewhere."""
    if n != mpmath.floor(n) or n < 0:
        return mpmath.hermite(n, x / mpmath.sqrt(2), **options) / mpmath.sqrt(2) ** n
    previous, value = mpmath.mpf(0), mpmath.mpf(1)
    for k in range(int(n)):
        previous, value = value, x * value - k * previous
    return value


def _integer(value: Exact) -> bool:
    """Whether a value is a finite whole number, where a NaN or an infinity is not."""
    return mpmath.isfinite(value) and value == int(value)


def _nearest_away(x: Exact) -> Exact:
    """The nearest integer with a tie going away from zero, as C's lround gives it."""
    return mpmath.sign(x) * mpmath.floor(abs(x) + mpmath.mpf(1) / 2)


def _multifactorial(n: Exact, k: Exact) -> Exact:
    """The product of n, n - k, n - 2k, ... down to a positive factor, for a whole n >= 0 and a whole k >= 1."""
    if not (_integer(n) and n >= 0 and _integer(k) and k >= 1):
        return mpmath.mpf("nan")
    value, term = mpmath.mpf(1), n
    while term >= 1:
        value, term = value * term, term - k
    return value


def _stirling2(n: Exact, k: Exact) -> Exact:
    """The Stirling number of the second kind: the splits of n items into k nonempty blocks, for whole n and k >= 0."""
    if not (_integer(n) and n >= 0 and _integer(k) and k >= 0):
        return mpmath.mpf("nan")
    return mpmath.mpf(mpmath.stirling2(int(n), int(k)))


def _multigammaln(a: Exact, d: int) -> Exact:
    """The log of the multivariate gamma function of dimension d, for a > (d - 1) / 2 and NaN for any other a."""
    if not a > mpmath.mpf(d - 1) / 2:
        return mpmath.mpf("nan")
    constant = mpmath.mpf(d * (d - 1)) / 4 * mpmath.log(mpmath.pi)
    return constant + sum(mpmath.loggamma(a - mpmath.mpf(j) / 2) for j in range(d))


def _assoc_legendre(n: int, m: int, x: Exact) -> Exact:
    """P_n^m(x) for whole 0 <= m <= n with the Condon-Shortley phase: (-1)**m (1 - x**2)**(m / 2) times the m-th
    derivative of P_n, which is a finite sum over the integer coefficients of P_n."""
    total = mpmath.mpf(0)
    for k in range(n // 2 + 1):
        power = n - 2 * k
        if power >= m:
            coefficient = (-1) ** k * mpmath.binomial(n, k) * mpmath.binomial(2 * n - 2 * k, n)
            total += coefficient * mpmath.factorial(power) / mpmath.factorial(power - m) * x ** (power - m)
    return (-1) ** m * mpmath.power(1 - x * x, mpmath.mpf(m) / 2) * total / mpmath.mpf(2) ** n


def _assoc_legendre_p(n: Exact, m: Exact, x: Exact) -> Exact:
    """P_n^m(x) as scipy.special.assoc_legendre_p gives it: zero for |m| > n, and for a negative m the factor
    (-1)**|m| (n - |m|)! / (n + |m|)! times P_n^|m|. NaN for a non-whole argument or x outside [-1, 1]."""
    if not (_integer(n) and n >= 0 and _integer(m) and -1 <= x <= 1):
        return mpmath.mpf("nan")
    degree, order = int(n), int(abs(m))
    if order > degree:
        return mpmath.mpf(0)
    value = _assoc_legendre(degree, order, x)
    scale = (-1) ** order * mpmath.factorial(degree - order) / mpmath.factorial(degree + order)
    return value * scale if m < 0 else value


def _sph_legendre_p(n: Exact, m: Exact, theta: Exact) -> Exact:
    """The normalized associated Legendre function at an angle, as scipy.special.sph_legendre_p gives it:
    sqrt((2n + 1) / (4 pi) (n - |m|)! / (n + |m|)!) P_n^|m|(cos theta), with the sign (-1)**|m| for a negative m, and
    zero for |m| > n. NaN for a non-whole argument or an infinite angle."""
    if not (_integer(n) and n >= 0 and _integer(m) and mpmath.isfinite(theta)):
        return mpmath.mpf("nan")
    degree, order = int(n), int(abs(m))
    if order > degree:
        return mpmath.mpf(0)
    ratio = mpmath.factorial(degree - order) / mpmath.factorial(degree + order)
    norm = mpmath.sqrt((2 * degree + 1) / (4 * mpmath.pi) * ratio)
    value = norm * _assoc_legendre(degree, order, mpmath.cos(theta))
    return value * (-1) ** order if m < 0 else value


# name, then the function over mpmath numbers; a name of NumPy's spelling shares the row of krn's
ELEMENTARY: dict[str, Callable[..., Exact]] = {
    "sqrt": mpmath.sqrt, "cbrt": mpmath.cbrt, "rsqrt": lambda x: 1 / mpmath.sqrt(x), "recip": lambda x: 1 / x,
    "rcbrt": lambda x: 1 / mpmath.cbrt(x), "square": lambda x: x * x, "exp": mpmath.exp,
    "exp2": lambda x: mpmath.power(2, x), "exp10": lambda x: mpmath.power(10, x), "expm1": mpmath.expm1,
    "log": mpmath.log, "log2": mpmath.log2 if hasattr(mpmath, "log2") else lambda x: mpmath.log(x, 2),
    "log10": mpmath.log10, "log1p": mpmath.log1p, "sin": mpmath.sin, "cos": mpmath.cos, "tan": mpmath.tan,
    "asin": mpmath.asin, "acos": mpmath.acos, "atan": mpmath.atan, "sinh": mpmath.sinh, "cosh": mpmath.cosh,
    "tanh": mpmath.tanh, "asinh": mpmath.asinh, "acosh": mpmath.acosh, "atanh": mpmath.atanh,
    "sinpi": mpmath.sinpi, "cospi": mpmath.cospi, "tanpi": lambda x: mpmath.sinpi(x) / mpmath.cospi(x),
    "sinc": _sinc, "cosm1": lambda x: mpmath.cos(x) - 1, "erf": mpmath.erf, "erfc": mpmath.erfc,
    "erfi": mpmath.erfi, "erfcx": lambda x: mpmath.exp(x * x) * mpmath.erfc(x), "gamma": mpmath.gamma,
    "rgamma": mpmath.rgamma, "digamma": mpmath.digamma, "psi": mpmath.digamma,
    "gammaln": lambda x: mpmath.log(abs(mpmath.gamma(x))), "hypot": mpmath.hypot, "atan2": mpmath.atan2,
    "pow": mpmath.power, "float_power": mpmath.power, "fma": lambda x, y, z: x * y + z,
    "fmod": _truncated_remainder,
    "remainder": _ieee_remainder, "rhypot": lambda x, y: 1 / _length(x, y),
    "norm3d": _length, "rnorm3d": lambda x, y, z: 1 / _length(x, y, z),
    "norm4d": _length, "rnorm4d": lambda x, y, z, w: 1 / _length(x, y, z, w),
    "deg2rad": mpmath.radians, "radians": mpmath.radians, "rad2deg": mpmath.degrees, "degrees": mpmath.degrees,
    "expit": lambda x: 1 / (1 + mpmath.exp(-x)), "sigmoid": lambda x: 1 / (1 + mpmath.exp(-x)),
    "logit": lambda x: mpmath.log(x / (1 - x)), "softplus": lambda x: mpmath.log1p(mpmath.exp(x)),
    "log_expit": lambda x: -mpmath.log1p(mpmath.exp(-x)),
    "logaddexp": lambda x, y: mpmath.log(mpmath.exp(x) + mpmath.exp(y)),
    "logaddexp2": lambda x, y: mpmath.log(mpmath.power(2, x) + mpmath.power(2, y), 2),
    "xlogy": lambda x, y: mpmath.mpf(0) if x == 0 and not mpmath.isnan(y) else x * mpmath.log(y),
    "xlog1py": lambda x, y: mpmath.mpf(0) if x == 0 and not mpmath.isnan(y) else x * mpmath.log1p(y),
    "exprel": lambda x: mpmath.mpf(1) if x == 0 else mpmath.expm1(x) / x,
    "j0": lambda x: mpmath.besselj(0, x), "j1": lambda x: mpmath.besselj(1, x),
    "y0": lambda x: mpmath.bessely(0, x), "y1": lambda x: mpmath.bessely(1, x),
    "i0": lambda x: mpmath.besseli(0, x), "i1": lambda x: mpmath.besseli(1, x),
    "k0": lambda x: mpmath.besselk(0, x), "k1": lambda x: mpmath.besselk(1, x),
    "ndtr": mpmath.ncdf, "ellipk": mpmath.ellipk, "ellipe": mpmath.ellipe,
    "log_ndtr": _log_ndtr, "owens_t": _owens_t, "airy": _airy, "airye": _airye,
    "abs": abs, "fabs": abs, "absolute": abs,
    "relu": lambda x: x if x > 0 or mpmath.isnan(x) else mpmath.mpf(0), "silu": lambda x: x / (1 + mpmath.exp(-x)),
    "gelu": lambda x: x * mpmath.erfc(-x / mpmath.sqrt(2)) / 2, "nearbyint": mpmath.nint,
    "logb": lambda x: mpmath.floor(mpmath.log(abs(x), 2)), "ilogb": lambda x: mpmath.floor(mpmath.log(abs(x), 2)),
    "div": lambda x, y: x / y, "scalbn": lambda x, n: x * mpmath.power(2, n),
    "scalbln": lambda x, n: x * mpmath.power(2, n), "airy_ai": mpmath.airyai,
    "lambertw_minus_one": lambda x: mpmath.lambertw(x, -1),
    "sincos": lambda x: (mpmath.sin(x), mpmath.cos(x)), "sincospi": lambda x: (mpmath.sinpi(x), mpmath.cospi(x)),
    "replace_nan": lambda x, value: value if mpmath.isnan(x) else x,
    "replace_eq": lambda x, threshold, value: value if x == threshold else x,
    "replace_ne": lambda x, threshold, value: value if x != threshold else x,
    "replace_lt": lambda x, threshold, value: value if x < threshold else x,
    "replace_le": lambda x, threshold, value: value if x <= threshold else x,
    "replace_gt": lambda x, threshold, value: value if x > threshold else x,
    "replace_ge": lambda x, threshold, value: value if x >= threshold else x,
}  # fmt: skip
ELEMENTARY |= {"add": lambda x, y: x + y, "sub": lambda x, y: x - y, "mul": lambda x, y: x * y}
ELEMENTARY |= {"cbrt": _real_cube_root, "rcbrt": lambda x: 1 / _real_cube_root(x), "fdim": _positive_difference}
ELEMENTARY |= {
    "sindg": lambda x: mpmath.sin(mpmath.radians(x)), "cosdg": lambda x: mpmath.cos(mpmath.radians(x)),
    "tandg": lambda x: mpmath.tan(mpmath.radians(x)), "cotdg": lambda x: mpmath.cot(mpmath.radians(x)),
    "remquo": _remainder_and_quotient,
    "chebyshev_polynomial_v": lambda x, n: _third_or_fourth(x, n, fourth=False),
    "chebyshev_polynomial_w": lambda x, n: _third_or_fourth(x, n, fourth=True),
    "shifted_chebyshev_polynomial_v": lambda x, n: _third_or_fourth(2 * x - 1, n, fourth=False),
    "shifted_chebyshev_polynomial_w": lambda x, n: _third_or_fourth(2 * x - 1, n, fourth=True),
}  # fmt: skip
ELEMENTARY |= {
    "llrint": mpmath.nint, "lrint": mpmath.nint, "llround": _nearest_away, "lround": _nearest_away,
    "factorial2": lambda n: _multifactorial(n, mpmath.mpf(2)), "factorialk": _multifactorial,
    "stirling2": _stirling2, "multigammaln": _multigammaln, "legendre_p": mpmath.legendre,
    "assoc_legendre_p": _assoc_legendre_p, "sph_legendre_p": _sph_legendre_p,
}  # fmt: skip


# an orthogonal polynomial of a whole order n at x, by SciPy's order of the arguments and then by PyTorch's; a Bessel
# function of a real order; and the confluent hypergeometric functions: mpmath's, where SciPy's float64 is the less
# exact of the 2 in an `f64` cell
# the edges where krn takes the limit and a library's value is a quirk (owner, 2026-11-18): each names what the
# library gives there
def _gegenbauer(n: Exact, alpha: Exact, x: Exact, **options: int) -> Exact:
    """The Gegenbauer polynomial, and one at degree 0 for every alpha: SciPy and mpmath give 0 at alpha = 0."""
    return mpmath.mpf(1) if n == 0 else mpmath.gegenbauer(n, alpha, x, **options)


def _gauss(a: Exact, b: Exact, c: Exact, x: Exact, **options: int) -> Exact:
    """The Gauss hypergeometric function, and one at x = 0 for every c: mpmath has no value at c = 0 there, and
    SciPy gives one."""
    return mpmath.mpf(1) if x == 0 else mpmath.hyp2f1(a, b, c, x, **options)


def _tricomi(a: Exact, b: Exact, x: Exact, **options: int) -> Exact:
    """Tricomi's function, and one at a = 0 for every b and x: SciPy and mpmath give an infinity at x = 0 for b
    of 2 or more."""
    return mpmath.mpf(1) if a == 0 else mpmath.hyperu(a, b, x, **options)


def _chi_square(v: Exact, x: Exact) -> Exact:
    """The chi-square distribution with v degrees of freedom at x where it is an integral, v > 0 and x >= 0, and
    SciPy's value elsewhere, which says what the edges are."""
    if v > 0 and x >= 0:
        return mpmath.gammainc(v / 2, 0, x / 2, regularized=True)
    return _lifted(scipy.special.chdtr(float(v), float(x)))


def _chi_square_tail(v: Exact, x: Exact) -> Exact:
    """The chi-square survival function, as `_chi_square` is the distribution: SciPy's float64 is 144 units off at
    (1, 2), where the value is erfc(1)."""
    if v > 0 and x >= 0:
        return mpmath.gammainc(v / 2, x / 2, mpmath.inf, regularized=True)
    return _lifted(scipy.special.chdtrc(float(v), float(x)))


def _log_beta(a: Exact, b: Exact) -> Exact:
    """The logarithm of the beta function for 2 positive operands, by the 3 log gammas, and SciPy's value elsewhere.
    Next to (1, 1), where the value is near zero, SciPy's float64 is 90 units off."""
    if a > 0 and b > 0:
        return mpmath.loggamma(a) + mpmath.loggamma(b) - mpmath.loggamma(a + b)
    return _lifted(scipy.special.betaln(float(a), float(b)))


def _dirichlet(x: Exact, n: Exact) -> Exact:
    """The Dirichlet kernel sin(n x / 2) / (n sin(x / 2)) of a whole n >= 1, and a NaN for any other n, as SciPy
    gives. It is computed at 80 digits, so the phase n x / 2 of the largest whole operands of an integer cell
    (2**53 each) keeps its digits, which SciPy's float64 loses."""
    if not (mpmath.isfinite(x) and mpmath.isfinite(n)) or n < 1 or n != int(n):
        return mpmath.nan
    with mpmath.workdps(80):
        below = mpmath.sin(x / 2)
        return mpmath.mpf(1) if below == 0 else mpmath.sin(n * x / 2) / (n * below)


def _sine_cosine_integrals(x: Exact) -> tuple[Exact, Exact]:
    """Si(x) and Ci(|x|), as SciPy pairs them, and SciPy's pair at an infinity or a NaN. Next to the zero of Ci at
    3.38, SciPy's float64 is 500 units off."""
    if not mpmath.isfinite(x):
        sine, cosine = scipy.special.sici(float(x))
        return _lifted(sine), _lifted(cosine)
    return mpmath.si(x), mpmath.ci(abs(x))


FINER: dict[str, Callable[..., Exact | tuple[Exact, Exact]]] = {
    "legendre": mpmath.legendre, "chebyt": mpmath.chebyt, "chebyu": mpmath.chebyu, "hermite": mpmath.hermite,
    "laguerre": lambda n, x, **o: mpmath.laguerre(n, 0, x, **o), "genlaguerre": mpmath.laguerre,
    "gegenbauer": _gegenbauer, "jacobi": mpmath.jacobi,
    "chebyc": lambda n, x, **o: 2 * mpmath.chebyt(n, x / 2, **o),
    "chebys": lambda n, x, **o: mpmath.chebyu(n, x / 2, **o),
    "hermitenorm": _hermitenorm,
    "assoc_laguerre": lambda x, n, k, **o: mpmath.laguerre(n, k, x, **o),
    "sh_jacobi": lambda n, p, q, x, **o: (
        mpmath.jacobi(n, p - q, q - 1, 2 * x - 1, **o) / mpmath.binomial(2 * n + p - 1, n)
    ),
    "sh_legendre": lambda n, x, **o: mpmath.legendre(n, 2 * x - 1, **o),
    "sh_chebyt": lambda n, x, **o: mpmath.chebyt(n, 2 * x - 1, **o),
    "sh_chebyu": lambda n, x, **o: mpmath.chebyu(n, 2 * x - 1, **o),
    "jv": mpmath.besselj, "yv": mpmath.bessely, "iv": mpmath.besseli, "kv": mpmath.besselk,
    "jn": mpmath.besselj, "yn": mpmath.bessely, "kn": mpmath.besselk,
    "i0e": _scaled_first(0), "i1e": _scaled_first(1),
    "hyp0f1": mpmath.hyp0f1, "hyp1f1": mpmath.hyp1f1, "hyp2f1": _gauss, "hyperu": _tricomi,
    "kl_div": _kl_div, "chdtr": _chi_square, "chdtrc": _chi_square_tail, "betaln": _log_beta,
    "sici": _sine_cosine_integrals, "diric": _dirichlet,
}  # fmt: skip
FINER |= {f"eval_{name}": function for name, function in FINER.items() if hasattr(scipy.special, f"eval_{name}")}
FINER |= builders.special_references()  # those SciPy alone had, each from its definition over a stated domain
FINER |= {
    "legendre_polynomial_p": lambda x, n, **o: mpmath.legendre(n, x, **o),
    "chebyshev_polynomial_t": lambda x, n, **o: mpmath.chebyt(n, x, **o),
    "chebyshev_polynomial_u": lambda x, n, **o: mpmath.chebyu(n, x, **o),
    "hermite_polynomial_h": lambda x, n, **o: mpmath.hermite(n, x, **o),
    "hermite_polynomial_he": lambda x, n, **o: FINER["hermitenorm"](n, x, **o),
    "laguerre_polynomial_l": lambda x, n, **o: mpmath.laguerre(n, 0, x, **o),
    "shifted_chebyshev_polynomial_t": lambda x, n, **o: mpmath.chebyt(n, 2 * x - 1, **o),
    "shifted_chebyshev_polynomial_u": lambda x, n, **o: mpmath.chebyu(n, 2 * x - 1, **o),
}  # fmt: skip
ELEMENTARY |= {name: function for name, function in FINER.items() if name not in ELEMENTARY}
# functions whose value at an infinity or a NaN the library gives by IEEE's rules, where mpmath raises or gives a NaN
SPECIAL_BY_LIBRARY = frozenset(
    {"atan2", "hypot", "k0", "k1", "i0", "i1", "j0", "j1", "y0", "y1", "pow", "erf", "erfc", "i0e", "i1e"}
)
# krn's name of a polynomial of order n at x, then SciPy's function of (n, x)
EVALUATED = {
    "chebyt": "eval_chebyt", "chebyu": "eval_chebyu", "chebyc": "eval_chebyc", "chebys": "eval_chebys",
    "gegenbauer": "eval_gegenbauer", "genlaguerre": "eval_genlaguerre", "hermite": "eval_hermite",
    "hermitenorm": "eval_hermitenorm", "jacobi": "eval_jacobi", "laguerre": "eval_laguerre",
    "legendre": "eval_legendre", "sh_chebyt": "eval_sh_chebyt", "sh_chebyu": "eval_sh_chebyu",
    "sh_jacobi": "eval_sh_jacobi", "sh_legendre": "eval_sh_legendre",
}  # fmt: skip
# krn's name of a polynomial at x of order n, as PyTorch orders them, then SciPy's function of (n, x)
SWAPPED = {
    "chebyshev_polynomial_t": "eval_chebyt", "chebyshev_polynomial_u": "eval_chebyu",
    "hermite_polynomial_h": "eval_hermite", "hermite_polynomial_he": "eval_hermitenorm",
    "laguerre_polynomial_l": "eval_laguerre", "legendre_polynomial_p": "eval_legendre",
    "shifted_chebyshev_polynomial_t": "eval_sh_chebyt", "shifted_chebyshev_polynomial_u": "eval_sh_chebyu",
}  # fmt: skip
# a name of the table that another name's reference answers: a synonym, or a version of a function
ALIASES = {"loggamma": "gammaln", "Γ": "gamma"}
# krn's name, then NumPy's, where they differ
NUMPY_NAMES = {
    "acos": "arccos", "asin": "arcsin", "atan": "arctan", "acosh": "arccosh", "asinh": "arcsinh",
    "atanh": "arctanh", "atan2": "arctan2", "pow": "power", "recip": "reciprocal", "conjugate": "conj",
    "max": "maximum", "min": "minimum", "sub": "subtract", "mul": "multiply",
}  # fmt: skip
REAL_ONLY = frozenset({"abs", "fabs", "absolute"})  # their complex value is a real number
# a directed function: the exact operation over fractions, placed on the grid of the type on its side
DIRECTED: dict[str, Callable[..., Fraction]] = {
    "add": lambda x, y: x + y, "sub": lambda x, y: x - y, "mul": lambda x, y: x * y, "div": lambda x, y: x / y,
    "recip": lambda x: 1 / x, "fma": lambda x, y, z: x * y + z,
}  # fmt: skip
SIDES = {"rd": "down", "ru": "up", "rz": "zero"}
# a class of `is_`: the test over the values widened to float64, which keeps every class, and the least normal
# of the type
CLASSED: dict[str, Callable[[np.ndarray, float], np.ndarray]] = {
    "nan": lambda x, least: np.isnan(x), "inf": lambda x, least: np.isinf(x),
    "finite": lambda x, least: np.isfinite(x), "zero": lambda x, least: x == 0,
    "negative": lambda x, least: np.signbit(x) & ~np.isnan(x),
    "positive": lambda x, least: ~np.signbit(x) & ~np.isnan(x),
    "normal": lambda x, least: np.isfinite(x) & (np.abs(x) >= least),
    "subnormal": lambda x, least: (x != 0) & (np.abs(x) < least),
}  # fmt: skip


def _wrapped(value: int, bits: int, signed: bool) -> int:
    """An integer modulo 2**bits, read as a signed or an unsigned value of that width."""
    value &= (1 << bits) - 1
    return value - (1 << bits) if signed and value >> (bits - 1) else value


def _held(value: int, bits: int, signed: bool) -> int:
    low, high = (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if signed else (0, (1 << bits) - 1)
    return min(max(value, low), high)


def _leading_zeros(x: int, bits: int, signed: bool) -> int:
    return bits - (x & ((1 << bits) - 1)).bit_length()


def _lowest_set(x: int, bits: int, signed: bool) -> int:
    masked = x & ((1 << bits) - 1)
    return (masked & -masked).bit_length()


# an integer function: Python integers of any size, then the width and the sign of the type
WHOLE: dict[str, Callable[..., int]] = {
    "abs_diff": lambda x, y, bits, signed: abs(x - y),
    "avg": lambda x, y, bits, signed: (x + y + 1) >> 1,
    "popc": lambda x, bits, signed: (x & ((1 << bits) - 1)).bit_count(),
    "bitwise_count": lambda x, bits, signed: abs(x).bit_count(),
    "clz": _leading_zeros,
    "ffs": _lowest_set,
    "brev": lambda x, bits, signed: _wrapped(int(format(x & ((1 << bits) - 1), f"0{bits}b")[::-1], 2), bits, signed),
    "saturating_add": lambda x, y, bits, signed: _held(x + y, bits, signed),
    "saturating_sub": lambda x, y, bits, signed: _held(x - y, bits, signed),
    "fdim": lambda x, y, bits, signed: _wrapped(x - y, bits, signed) if x > y else 0,
    "fma": lambda x, y, z, bits, signed: _wrapped(x * y + z, bits, signed),
    "copysign": lambda x, y, bits, signed: _wrapped(-abs(x) if y < 0 else abs(x), bits, signed),
    "square": lambda x, bits, signed: _wrapped(x * x, bits, signed),
    "add": lambda x, y, bits, signed: _wrapped(x + y, bits, signed),
    "sub": lambda x, y, bits, signed: _wrapped(x - y, bits, signed),
    "mul": lambda x, y, bits, signed: _wrapped(x * y, bits, signed),
    "relu": lambda x, bits, signed: max(x, 0),
    "fabs": lambda x, bits, signed: _wrapped(abs(x), bits, signed),
    **dict.fromkeys(("rint", "floor", "ceil", "trunc", "round", "nearbyint"), lambda x, bits, signed: x),
    "replace_eq": lambda x, threshold, value, bits, signed: value if x == threshold else x,
    "replace_ne": lambda x, threshold, value, bits, signed: value if x != threshold else x,
    "replace_lt": lambda x, threshold, value, bits, signed: value if x < threshold else x,
    "replace_le": lambda x, threshold, value, bits, signed: value if x <= threshold else x,
    "replace_gt": lambda x, threshold, value, bits, signed: value if x > threshold else x,
    "replace_ge": lambda x, threshold, value, bits, signed: value if x >= threshold else x,
    "checked_add": lambda x, y, bits, signed: x + y,
    "checked_sub": lambda x, y, bits, signed: x - y,
    "checked_mul": lambda x, y, bits, signed: x * y,
    "checked_neg": lambda x, bits, signed: -x,
    "checked_abs": lambda x, bits, signed: abs(x),
    "checked_shl": lambda x, count, bits, signed: x << count,
    "cdiv": lambda x, y, bits, signed: -(-x // y),
    "ilogb": lambda x, bits, signed: abs(x).bit_length() - 1 if x else -(1 << 31),
}  # fmt: skip
# an integer function that raises outside the operands it is defined for, with the test of those operands: the
# result must stay in the type, between `low` and `high`, and a divisor is nonzero. A kernel that raises for one
# element fails its whole launch, so a cell is measured over the defined operands (`Measurement.operands`), and the
# raising itself is tested by tests/integration/test_checked_boundary.py
DEFINED: dict[str, Callable[..., bool]] = {
    "checked_add": lambda x, y, low, high: low <= x + y <= high,
    "checked_sub": lambda x, y, low, high: low <= x - y <= high,
    "checked_mul": lambda x, y, low, high: low <= x * y <= high,
    "checked_neg": lambda x, low, high: low <= -x <= high,
    "checked_abs": lambda x, low, high: abs(x) <= high,
    "checked_shl": lambda x, count, low, high: 0 <= count < high.bit_length() + (low < 0) and low <= x << count <= high,
    "cdiv": lambda x, y, low, high: y != 0 and low <= -(-x // y) <= high,
    "fmod": lambda x, y, low, high: y != 0,
    # a float function of an integer rounds to the integer's own type, so the rounded value must be in it
    "exp": lambda x, low, high: x <= math.log(high),
    "log": lambda x, low, high: x >= 1,
    "sin": lambda x, low, high: low <= round(math.sin(x)),
    "sqrt": lambda x, low, high: x >= 0,
}


# the functions of `krn.math` that are closed over the fractions, each over Python's `Fraction`
WHOLE_FRACTIONS: dict[str, Callable[[Fraction], int]] = {"rd": math.floor, "ru": math.ceil, "rz": math.trunc}
FRACTIONS: dict[str, Callable[..., Fraction | None]] = {
    "add": lambda x, y: x + y, "sub": lambda x, y: x - y, "mul": lambda x, y: x * y, "div": lambda x, y: x / y,
    "recip": lambda x: 1 / x, "sign": lambda x: Fraction((x > 0) - (x < 0)), "square": lambda x: x * x,
    **dict.fromkeys(("abs", "absolute", "fabs"), abs),
    "floor": lambda x: Fraction(math.floor(x)), "ceil": lambda x: Fraction(math.ceil(x)),
    "trunc": lambda x: Fraction(math.trunc(x)),
    **dict.fromkeys(("round", "rint", "nearbyint"), lambda x: Fraction(round(x))),
    **{
        f"{name}_{mode}": lambda x, whole=whole: Fraction(whole(x))
        for name in ("round", "rint", "nearbyint")
        for mode, whole in WHOLE_FRACTIONS.items()
    },
    "fmax": max, "fmin": min, "where": lambda flag, x, y: x if flag else y,
    "replace_eq": lambda x, threshold, value: value if x == threshold else x,
    "replace_ne": lambda x, threshold, value: value if x != threshold else x,
    "replace_lt": lambda x, threshold, value: value if x < threshold else x,
    "replace_le": lambda x, threshold, value: value if x <= threshold else x,
    "replace_gt": lambda x, threshold, value: value if x > threshold else x,
    "replace_ge": lambda x, threshold, value: value if x >= threshold else x,
    # an interval whose ends are out of order holds nothing, so it has no value to check
    "clip": lambda x, low, high: min(max(x, low), high) if low <= high else None,
    "conj": lambda x: x, "conjugate": lambda x: x,
}  # fmt: skip


def _fractions(function: Callable[..., Fraction | None]) -> Callable[..., tuple[np.ndarray, ...]]:
    """A function over `Fraction` as a reference: an array of its values, None where it has none, as where it
    divides by zero."""

    def one(*arguments: Fraction) -> Fraction | None:
        with suppress(ZeroDivisionError):
            return function(*arguments)
        return None

    def evaluated(*operands: np.ndarray) -> tuple[np.ndarray, ...]:
        columns = [
            [Fraction(int(num), int(den)) for num, den in zip(operand["num"], operand["den"], strict=True)]
            if operand.dtype.names
            else operand.tolist()  # a flag, as `where` takes one
            for operand in operands
        ]
        return (np.array([one(*row) for row in zip(*columns, strict=True)], object),)

    return evaluated


def _round_parts(z: Exact) -> Exact:
    """A complex value with each part at the nearest whole number, a tie at the even one, as NumPy rounds it."""
    return mpmath.mpc(mpmath.nint(z.real), mpmath.nint(z.imag))


def _lifted(value: complex | float | int | np.generic) -> Exact:
    if isinstance(value, (complex, np.complexfloating)):
        return mpmath.mpc(float(value.real), float(value.imag))
    return mpmath.mpf(float(value))


@dataclass(frozen=True)
class Reference:
    """The exact values of a function: `source` names the library, and `exact` says it is finer than float64."""

    source: str
    function: Callable[..., tuple[np.ndarray, ...]]
    exact: bool
    typed: bool = False  # the function reads the type of its operands, so a record of halves reaches it as it is

    def values(self, *operands: np.ndarray | int | float) -> tuple[np.ndarray, ...]:
        """One array a result, each of shape (n,): mpmath numbers for a float or complex cell, or NumPy integers.

        A c32 operand, a record of two halves, reaches the function as the complex128 array of the same values."""
        given = (
            operands
            if self.typed
            else [paired(operand) if isinstance(operand, np.ndarray) else operand for operand in operands]
        )
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            return self.function(*given)

    @cached_property
    def digest(self) -> str:
        """What the reference computes, as text: the source of each function of this module it reaches, the name of
        each library function, and the versions of mpmath and SciPy. A record keeps it in its key, so a cell is
        measured again when its reference changes."""
        return "\n".join((self.source, mpmath.__version__, scipy.__version__, *_described(self.function, set())))


def _described(function: Callable[..., Computed], seen: set[int]) -> Iterator[str]:
    """The text of a function a reference calls: its source, and that of each function it closes over or names, where
    this module, `builders` or the grid helper wrote it, with the source of each of their classes it names or
    holds a value of; its name where a library did."""
    if id(function) in seen:
        return
    seen.add(id(function))
    code = getattr(function, "__code__", None)
    if code is None or getattr(function, "__module__", None) not in WRITTEN:
        yield f"{getattr(function, '__module__', '')}.{getattr(function, '__name__', type(function).__name__)}"
        return
    yield inspect.getsource(function)
    closed = [cell.cell_contents for cell in getattr(function, "__closure__", None) or ()]
    named = [getattr(function, "__globals__", {}).get(name) for name in code.co_names]
    for reached in (*closed, *named):
        # a class a reference names, or the class of a value it closes over, such as the grid of a narrow type
        kind = reached if isinstance(reached, type) else type(reached)
        if kind.__module__ in WRITTEN[1:] and id(kind) not in seen:
            seen.add(id(kind))
            yield inspect.getsource(kind)
        elif callable(reached) and not isinstance(reached, type):
            yield from _described(reached, seen)


def _decided(
    function: Callable[..., Exact | tuple[Exact, ...]], arguments: tuple[Exact | int | float, ...]
) -> Computed:
    """The value of an mpmath function, asked again with `zeroprec` where it raises because it cannot tell a
    hypergeometric sum from zero. An orthogonal polynomial at one of its roots, or a series that ends, is exactly
    zero there, as SciPy returns; a function that takes no such option stays without a value."""
    try:
        return function(*arguments)
    except ValueError:
        return function(*arguments, zeroprec=4 * MP.prec)


def _mpmath(
    function: Callable[..., Exact | tuple[Exact, ...]],
    real: bool,
    special: Callable[..., np.generic | float] | None = None,
) -> Callable[..., tuple[np.ndarray, ...]]:
    """A function over mpmath numbers as a reference: one array a value it returns.

    `special` is the library's function of the same name, which gives the value at an infinity or a NaN."""

    def one(*arguments: Exact | int | float) -> tuple[Exact, ...]:
        edge = any(isinstance(item, mpmath.mpf) and not mpmath.isfinite(item) for item in arguments)
        if special is not None and edge:
            with np.errstate(all="ignore"):
                return (_lifted(special(*[float(item) for item in arguments])),)
        try:
            value = _decided(function, arguments)
        except ValueError, ZeroDivisionError, OverflowError, TypeError, mpmath.libmp.NoConvergence:
            return ()
        values = value if isinstance(value, tuple) else (value,)
        return tuple(_real(item) for item in values) if real else values

    def evaluated(*operands: np.ndarray | int | float) -> tuple[np.ndarray, ...]:
        size = next(operand.shape[0] for operand in operands if isinstance(operand, np.ndarray))
        columns = [
            [_lifted(item) for item in operand] if isinstance(operand, np.ndarray) else [operand] * size
            for operand in operands
        ]
        rows = [one(*row) for row in zip(*columns, strict=True)]
        width = max((len(row) for row in rows), default=1) or 1
        missing = (mpmath.mpf("nan"),) * width  # an operand the function does not take
        return tuple(np.array([(row or missing)[index] for row in rows], object) for index in range(width))

    return evaluated


def _library(
    function: Callable[..., np.ndarray | tuple[np.ndarray, ...]], wide: type[np.generic]
) -> Callable[..., tuple[np.ndarray, ...]]:
    def evaluated(*operands: np.ndarray | int | float) -> tuple[np.ndarray, ...]:
        widened = [
            operand.astype(wide if operand.dtype.kind in "fcV" else np.int64)
            if isinstance(operand, np.ndarray)
            else operand
            for operand in operands
        ]
        results = function(*widened)
        each = results if isinstance(results, tuple) else (results,)
        return tuple(
            np.array(
                [
                    item if isinstance(item, (bool, int, np.integer, np.bool_)) else _lifted(item)
                    for item in np.asarray(result)
                ],
                object,
            )
            for result in each
        )

    return evaluated


def _in_type(function: Callable[..., np.ndarray | tuple[np.ndarray, ...]]) -> Callable[..., tuple[np.ndarray, ...]]:
    def evaluated(*operands: np.ndarray | int | float) -> tuple[np.ndarray, ...]:
        results = function(*operands)
        return tuple(np.asarray(result) for result in (results if isinstance(results, tuple) else (results,)))

    return evaluated


def _classed(test: Callable[[np.ndarray, float], np.ndarray]) -> Callable[..., tuple[np.ndarray, ...]]:
    def evaluated(*operands: np.ndarray | int | float) -> tuple[np.ndarray, ...]:
        (x,) = (operand for operand in operands if isinstance(operand, np.ndarray))
        if x.dtype in PARTS:  # infinite when a part is, else a NaN when a part is, else its larger part
            wide = paired(x)
            real, imag = np.abs(wide.real.astype(np.float64)), np.abs(wide.imag.astype(np.float64))
            endless = np.isinf(real) | np.isinf(imag)
            least = float(np.finfo(PARTS[x.dtype]).smallest_normal)
            return (test(np.where(endless, np.inf, np.maximum(real, imag)), least),)
        least = float(ml_dtypes.finfo(x.dtype).smallest_normal) if x.dtype.kind in "fV" else 1.0
        return (test(x.astype(np.float64), least),)

    return evaluated


def _whole(function: Callable[..., int]) -> Callable[..., tuple[np.ndarray, ...]]:
    def evaluated(*operands: np.ndarray | int | float) -> tuple[np.ndarray, ...]:
        arrays = [operand for operand in operands if isinstance(operand, np.ndarray)]
        dtype = arrays[0].dtype
        bits, signed = (1 if dtype.kind == "b" else dtype.itemsize * 8), dtype.kind == "i"
        rows = zip(*[[int(item) for item in array] for array in arrays], strict=True)
        return (np.array([function(*row, bits, signed) for row in rows], object),)

    return evaluated


def _directed(operation: Callable[..., Fraction], side: str, label: str) -> Callable[..., tuple[np.ndarray, ...]]:
    grid = FLOATS[label]
    place = {"down": floor_to, "up": ceil_to}

    def one(*row: np.generic) -> Exact:
        values = [float(item) for item in row]
        try:
            if not all(np.isfinite(values)):  # IEEE arithmetic of an infinity or a NaN has no side to round to
                return operation(*[mpmath.mpf(value) for value in values])
            exact = operation(*[Fraction(value) for value in values])
        except ZeroDivisionError:
            return mpmath.mpf("nan")
        if exact == 0:
            return mpmath.mpf(0)
        chosen = side if side != "zero" else "down" if exact > 0 else "up"
        return mpmath.mpf(float(place[chosen](exact, grid)))

    def evaluated(*operands: np.ndarray | int | float) -> tuple[np.ndarray, ...]:
        arrays = [operand for operand in operands if isinstance(operand, np.ndarray)]
        return (np.array([one(*row) for row in zip(*arrays, strict=True)], object),)

    return evaluated


def _directed_root(side: str, label: str) -> Callable[..., tuple[np.ndarray, ...]]:
    """The square root on its side of the grid of a type: the float whose square is not past x, or the one above."""
    grid = FLOATS[label]

    def one(item: np.generic) -> Exact:
        value = float(item)
        if not np.isfinite(value) or value <= 0:
            return mpmath.mpf("nan") if value < 0 or np.isnan(value) else mpmath.mpf(value)
        exact = Fraction(value)
        root = grid(np.sqrt(np.float64(value)))
        while Fraction(float(root)) ** 2 > exact:
            root = step(root, up=False)
        while Fraction(float(step(root, up=True))) ** 2 <= exact:
            root = step(root, up=True)
        if side == "up" and Fraction(float(root)) ** 2 != exact:
            root = step(root, up=True)
        return mpmath.mpf(float(root))

    def evaluated(*operands: np.ndarray | int | float) -> tuple[np.ndarray, ...]:
        array = next(operand for operand in operands if isinstance(operand, np.ndarray))
        return (np.array([one(item) for item in array], object),)

    return evaluated


def _placed(name: str, label: str) -> Callable[..., tuple[np.ndarray, ...]] | None:
    """The code the function `name` should give for operands of the narrow float `label`, or None where the grid
    of the type has no such function.

    It is mpmath's value placed on the grid as a conversion rounds it (tests/helpers/narrow_grid.py). Each operand
    is an array of the type and shape (n,), and the result is one array of n whole numbers."""
    grid = narrow_grid.Grid(label)
    if not grid.takes(name):
        return None

    def evaluated(*operands: np.ndarray | int | float) -> tuple[np.ndarray, ...]:
        codes = [operand.view(np.uint8).tolist() for operand in operands if isinstance(operand, np.ndarray)]
        return (np.array([grid.wanted(name, *row) for row in zip(*codes, strict=True)], object),)

    return evaluated


def _float_extras(name: str, label: str) -> Callable[..., Exact] | None:
    """A function of `krn.math` whose float meaning depends on the type: its largest finite value."""
    top = mpmath.mpf(float(ml_dtypes.finfo(FLOATS[label]).max))

    def bounded(total: Exact, x: Exact, y: Exact) -> Exact:
        """A sum of 2 finite values held at the largest finite one; any other sum is itself."""
        return min(max(total, -top), top) if mpmath.isfinite(x) and mpmath.isfinite(y) else total

    held = {
        "saturating_add": lambda x, y: bounded(x + y, x, y),
        "saturating_sub": lambda x, y: bounded(x - y, x, y),
    }
    plain = {"avg": lambda x, y: (x + y) / 2, "abs_diff": lambda x, y: abs(x - y)}
    return (held | plain).get(name)


@cache
def reference(name: str, label: str) -> Reference | None:
    """The reference of `math.<name>` for a cell of the type `label`, or None where no library has the function."""
    name = VERSION.sub("", name)  # a version of a function has the function's reference
    name = ALIASES.get(name, name)
    spelled = NUMPY_NAMES.get(name, name)
    if label in NARROW:
        placed = _placed(name, label)
        return None if placed is None else Reference("mpmath placed on the grid", placed, exact=True, typed=True)
    if label in RATIONALS:
        exact = FRACTIONS.get(name)
        return None if exact is None else Reference("fractions", _fractions(exact), exact=True, typed=True)
    if name.removeprefix("is_") in CLASSED and name.startswith("is_"):
        tested = _classed(CLASSED[name.removeprefix("is_")])
        return Reference("the bits of the value", tested, exact=True, typed=True)
    if label[0] in "iu":
        if name in WHOLE:
            return Reference("exact integers", _whole(WHOLE[name]), exact=True)
        function = getattr(np, spelled, None)
        return Reference("numpy", _in_type(function), exact=True) if callable(function) else None
    complex_cell = label[0] == "c"
    if name == "spacing" and label in FLOATS:  # the gap of the type itself, not of a widening
        return Reference("numpy", _in_type(_spacing), exact=True)
    stem, _, mode = name.rpartition("_")
    if not complex_cell and mode in SIDES and stem in DIRECTED:
        return Reference("exact fractions", _directed(DIRECTED[stem], SIDES[mode], label), exact=True)
    if not complex_cell and mode in SIDES and stem == "sqrt":
        return Reference("exact fractions", _directed_root(SIDES[mode], label), exact=True)
    if not complex_cell and (extra := _float_extras(name, label)) is not None:
        return Reference("mpmath", _mpmath(extra, real=True), exact=True)
    if complex_cell and name == "round":
        return Reference("mpmath", _mpmath(_round_parts, real=False), exact=True)
    if name in ELEMENTARY:
        library = getattr(scipy.special, spelled, None) or getattr(np, spelled, None)
        special = library if name in SPECIAL_BY_LIBRARY and not complex_cell else None
        real = not complex_cell or name in REAL_ONLY
        return Reference("mpmath", _mpmath(ELEMENTARY[name], real, special), exact=True)
    wide = np.complex128 if complex_cell else np.float64
    if name in SWAPPED:
        ordered = getattr(scipy.special, SWAPPED[name])
        return Reference("scipy", _library(lambda x, n: ordered(n, x), wide), exact=False)
    spelled = EVALUATED.get(name, spelled)
    for library, module in (("scipy", scipy.special), ("numpy", np)):
        function = getattr(module, spelled, None)
        if callable(function):
            return Reference(library, _library(function, wide), exact=False)
    return None
