"""Exact references of the special functions that SciPy alone had: each one in mpmath over a stated domain.

SciPy's float64 is not exact enough to judge an `f64` cell, and it is off by tens of units at some operands, so each
function here is written from its definition in mpmath, where its operands are finite and inside the domain its entry
states. Outside that domain the value is SciPy's, which says what the edges are: a NaN, an infinity, or the
convention of the library for an operand the definition does not cover. An inverse is SciPy's float64 refined by
Newton steps in mpmath, so SciPy gives the start and mpmath the digits. `gammasgn` stays SciPy's: it is exact in
float64, and it reads the sign of a zero, which an mpmath number does not hold.
"""

from collections.abc import Callable

import mpmath
import numpy as np
import scipy.special

type Exact = mpmath.mpf | mpmath.mpc
type Value = Exact | tuple[Exact, ...]
MP = mpmath.mp
HALF = mpmath.mpf(1) / 2


def _lifted(value: float | np.generic) -> mpmath.mpf:
    return mpmath.mpf(float(value))


def _within(name: str, domain: Callable[..., bool], exact: Callable[..., Value]) -> Callable[..., Value]:
    """`exact` for finite operands inside `domain`, and the value of SciPy's function `name` for any other."""
    library = getattr(scipy.special, name)

    def decided(*operands: Exact, **_: int) -> Value:
        if all(mpmath.isfinite(operand) for operand in operands) and domain(*operands):
            return exact(*operands)
        with np.errstate(all="ignore"):
            found = library(*[float(operand) for operand in operands])
        return tuple(_lifted(item) for item in found) if isinstance(found, tuple) else _lifted(found)

    return decided


def _whole(value: Exact) -> bool:
    return value == mpmath.floor(value)


def _lower(a: Exact, x: Exact) -> Exact:
    """The regularized lower incomplete gamma function P(a, x)."""
    return mpmath.gammainc(a, 0, x, regularized=True)


def _upper(a: Exact, x: Exact) -> Exact:
    """The regularized upper incomplete gamma function Q(a, x)."""
    return mpmath.gammainc(a, x, mpmath.inf, regularized=True)


def _beta_below(a: Exact, b: Exact, x: Exact) -> Exact:
    """The regularized incomplete beta function I_x(a, b)."""
    return mpmath.betainc(a, b, 0, x, regularized=True)


def _beta_above(a: Exact, b: Exact, x: Exact) -> Exact:
    """The complement 1 - I_x(a, b), as an integral of its own so that a value near zero keeps its digits."""
    return mpmath.betainc(a, b, x, 1, regularized=True)


def _refined(value: Callable[[Exact], Exact], slope: Callable[[Exact], Exact], wanted: Exact, start: float) -> Exact:
    """The root of value(t) = wanted from SciPy's float64 `start`, by 4 Newton steps in mpmath: each step doubles the
    digits, so a start good to 10 digits ends past the working precision. A start that is no finite positive number
    is the library's answer at an edge and is kept."""
    root = mpmath.mpf(start)
    if not mpmath.isfinite(root) or root <= 0:
        return root
    for _ in range(4):
        root -= (value(root) - wanted) / slope(root)
    return root


def _gamma_density(a: Exact) -> Callable[[Exact], Exact]:
    return lambda t: mpmath.exp((a - 1) * mpmath.log(t) - t - mpmath.loggamma(a))


def _beta_density(a: Exact, b: Exact) -> Callable[[Exact], Exact]:
    return lambda t: mpmath.exp((a - 1) * mpmath.log(t) + (b - 1) * mpmath.log1p(-t)) / mpmath.beta(a, b)


def _gammaincinv(a: Exact, y: Exact) -> Exact:
    start = scipy.special.gammaincinv(float(a), float(y))
    return _refined(lambda t: _lower(a, t), _gamma_density(a), y, start)


def _gammainccinv(a: Exact, y: Exact) -> Exact:
    start = scipy.special.gammainccinv(float(a), float(y))
    return _refined(lambda t: _upper(a, t), lambda t: -_gamma_density(a)(t), y, start)


def _betaincinv(a: Exact, b: Exact, y: Exact) -> Exact:
    start = scipy.special.betaincinv(float(a), float(b), float(y))
    return _refined(lambda t: _beta_below(a, b, t), _beta_density(a, b), y, start)


def _betainccinv(a: Exact, b: Exact, y: Exact) -> Exact:
    start = scipy.special.betainccinv(float(a), float(b), float(y))
    return _refined(lambda t: _beta_above(a, b, t), lambda t: -_beta_density(a, b)(t), y, start)


def _erfcinv(y: Exact) -> Exact:
    """The inverse of erfc, as the inverse of erf at 1 - y with the bits a small y needs to survive the difference."""
    with mpmath.workprec(MP.prec + 1100):
        return +mpmath.erfinv(1 - y)


def _ndtri(p: Exact) -> Exact:
    with mpmath.workprec(MP.prec + 1100):
        return +(mpmath.sqrt(2) * mpmath.erfinv(2 * p - 1))


def _ndtri_exp(y: Exact) -> Exact:
    """The normal quantile of exp(y) for y in (-2000, 0), with the bits that exp(y) needs beside one: the bits grow
    with -y, so a y past the bound keeps SciPy's value."""
    with mpmath.workprec(MP.prec + int(1.5 * abs(y)) + 64):
        return +(mpmath.sqrt(2) * mpmath.erfinv(2 * mpmath.exp(y) - 1))


def _zetac(x: Exact) -> Exact:
    """zeta(x) - 1 for |x| < 2000, with the bits the difference loses where zeta is near one, which grow with x."""
    with mpmath.workprec(MP.prec + int(max(x, 0)) + 32):
        return +(mpmath.zeta(x) - 1)


def _boxcox(x: Exact, lmbda: Exact) -> Exact:
    return mpmath.log(x) if lmbda == 0 else mpmath.powm1(x, lmbda) / lmbda


def _inv_boxcox(y: Exact, lmbda: Exact) -> Exact:
    return mpmath.exp(y) if lmbda == 0 else mpmath.exp(mpmath.log1p(lmbda * y) / lmbda)


def _inv_boxcox1p(y: Exact, lmbda: Exact) -> Exact:
    return mpmath.expm1(y) if lmbda == 0 else mpmath.expm1(mpmath.log1p(lmbda * y) / lmbda)


def _dawson(x: Exact) -> Exact:
    return mpmath.sqrt(mpmath.pi) / 2 * mpmath.exp(-x * x) * mpmath.erfi(x)


def _jacobi(u: Exact, m: Exact) -> tuple[Exact, Exact, Exact, Exact]:
    """sn, cn, dn and the amplitude of u at the parameter m in [0, 1]: the amplitude is asin(sn) carried over the
    half periods, which the quarter period K counts."""
    sn = mpmath.ellipfun("sn", u, m=m)
    turns = mpmath.mpf(0) if m == 1 else mpmath.nint(u / (2 * mpmath.ellipk(m)))
    amplitude = turns * mpmath.pi + (-1) ** int(turns) * mpmath.asin(sn)
    return sn, mpmath.ellipfun("cn", u, m=m), mpmath.ellipfun("dn", u, m=m), amplitude


def _huber(delta: Exact, r: Exact) -> Exact:
    size = abs(r)
    return r * r / 2 if size <= delta else delta * (size - delta / 2)


def _student(df: Exact, t: Exact) -> Exact:
    """Student's distribution with df degrees of freedom at t, from the incomplete beta function of its tail."""
    tail = _beta_below(df / 2, HALF, df / (df + t * t)) / 2
    return 1 - tail if t > 0 else tail


def _faddeeva(z: mpmath.mpc) -> mpmath.mpc:
    """w(z) = exp(-z**2) erfc(-iz) in the upper half plane. From |z| = 16 it is the asymptotic series
    (i / (sqrt(pi) z)) sum (2k - 1)!! / (2 z**2)**k, summed to the working precision, which its terms pass before
    they grow again at k near |z|**2. mpmath's erfc of a large complex operand keeps too few digits of the real part
    there: at (2**53, 6) / sqrt(2) it is off in the tenth digit at 40 digits."""
    if abs(z) < 16:
        return mpmath.exp(-z * z) * mpmath.erfc(-1j * z)
    total, term, order = mpmath.mpc(1), mpmath.mpc(1), 1
    while abs(term) > mpmath.mpf(2) ** -(MP.prec + 16):
        term *= (2 * order - 1) / (2 * z * z)
        total += term
        order += 1
    return 1j / (mpmath.sqrt(mpmath.pi) * z) * total


def _voigt(x: Exact, sigma: Exact, gamma: Exact) -> Exact:
    """The Voigt profile: the real part of the Faddeeva function at (x + i gamma) / (sigma sqrt(2))."""
    with mpmath.workprec(MP.prec + 128):
        z = mpmath.mpc(x, gamma) / (sigma * mpmath.sqrt(2))
        return +(_faddeeva(z).real / (sigma * mpmath.sqrt(2 * mpmath.pi)))


def _hyperbolic_integrals(x: Exact) -> tuple[Exact, Exact]:
    """Shi and Chi: Shi is odd and Chi is even, as SciPy has them for a negative x, where mpmath's Chi is complex."""
    size = abs(x)
    return mpmath.sign(x) * mpmath.shi(size), mpmath.chi(size)


def _one_zero_at_most(*values: Exact) -> bool:
    return all(value >= 0 for value in values) and sum(value == 0 for value in values) <= 1


def _probability(p: Exact) -> bool:
    return 0 <= p <= 1


def _inside(y: Exact) -> bool:
    return 0 < y < 1


# SciPy's name, the domain where the definition is used, and the definition in mpmath
ENTRIES: tuple[tuple[str, Callable[..., bool], Callable[..., Value]], ...] = (
    ("agm", lambda a, b: a > 0 and b > 0, mpmath.agm),
    ("beta", lambda a, b: a > 0 and b > 0, mpmath.beta),
    ("betainc", lambda a, b, x: a > 0 and b > 0 and _probability(x), _beta_below),
    ("betaincc", lambda a, b, x: a > 0 and b > 0 and _probability(x), _beta_above),
    ("betaincinv", lambda a, b, y: a > 0 and b > 0 and _inside(y), _betaincinv),
    ("betainccinv", lambda a, b, y: a > 0 and b > 0 and _inside(y), _betainccinv),
    ("bdtr", lambda k, n, p: _whole(k) and _whole(n) and 0 <= k < n and _probability(p),
     lambda k, n, p: _beta_above(k + 1, n - k, p)),
    ("bdtrc", lambda k, n, p: _whole(k) and _whole(n) and 0 <= k < n and _probability(p),
     lambda k, n, p: _beta_below(k + 1, n - k, p)),
    ("nbdtr", lambda k, n, p: _whole(k) and k >= 0 and n > 0 and _probability(p),
     lambda k, n, p: _beta_below(n, k + 1, p)),
    ("nbdtrc", lambda k, n, p: _whole(k) and k >= 0 and n > 0 and _probability(p),
     lambda k, n, p: _beta_above(n, k + 1, p)),
    ("pdtr", lambda k, m: _whole(k) and k >= 0 and m >= 0, lambda k, m: _upper(k + 1, m)),
    ("pdtrc", lambda k, m: _whole(k) and k >= 0 and m >= 0, lambda k, m: _lower(k + 1, m)),
    ("fdtr", lambda dfn, dfd, x: dfn > 0 and dfd > 0 and x >= 0,
     lambda dfn, dfd, x: _beta_below(dfn / 2, dfd / 2, dfn * x / (dfd + dfn * x))),
    ("fdtrc", lambda dfn, dfd, x: dfn > 0 and dfd > 0 and x >= 0,
     lambda dfn, dfd, x: _beta_above(dfn / 2, dfd / 2, dfn * x / (dfd + dfn * x))),
    ("gdtr", lambda a, b, x: a > 0 and b > 0 and x >= 0, lambda a, b, x: _lower(b, a * x)),
    ("gdtrc", lambda a, b, x: a > 0 and b > 0 and x >= 0, lambda a, b, x: _upper(b, a * x)),
    ("stdtr", lambda df, t: df > 0, _student),
    ("gammainc", lambda a, x: a > 0 and x >= 0, _lower),
    ("gammaincc", lambda a, x: a > 0 and x >= 0, _upper),
    ("gammaincinv", lambda a, y: a > 0 and _inside(y), _gammaincinv),
    ("gammainccinv", lambda a, y: a > 0 and _inside(y), _gammainccinv),
    ("binom", lambda n, k: 0 <= k <= n, mpmath.binomial),
    ("comb", lambda n, k: 0 <= k <= n, mpmath.binomial),
    ("perm", lambda n, k: 0 <= k <= n, lambda n, k: mpmath.gamma(n + 1) / mpmath.gamma(n - k + 1)),
    ("factorial", lambda n: n >= 0, mpmath.factorial),
    ("poch", lambda x, m: x > 0 and x + m > 0, mpmath.rf),
    ("polygamma", lambda n, x: _whole(n) and n >= 0 and x > 0, mpmath.polygamma),
    ("boxcox", lambda x, lmbda: x > 0, _boxcox),
    ("boxcox1p", lambda x, lmbda: x > -1, lambda x, lmbda: _boxcox(1 + x, lmbda) if lmbda else mpmath.log1p(x)),
    ("inv_boxcox", lambda y, lmbda: lmbda * y > -1, _inv_boxcox),
    ("inv_boxcox1p", lambda y, lmbda: lmbda * y > -1, _inv_boxcox1p),
    ("powm1", lambda x, y: x > 0, mpmath.powm1),
    ("dawsn", lambda x: True, _dawson),
    ("ellipeinc", lambda phi, m: m < 1, mpmath.ellipe),
    ("ellipkinc", lambda phi, m: m < 1, mpmath.ellipf),
    ("ellipkm1", lambda p: 0 < p <= 1, lambda p: mpmath.ellipk(1 - p)),
    ("ellipj", lambda u, m: _probability(m), _jacobi),
    ("elliprc", lambda x, y: x >= 0 and y > 0, mpmath.elliprc),
    ("elliprd", lambda x, y, z: _one_zero_at_most(x, y) and z > 0, mpmath.elliprd),
    ("elliprf", lambda x, y, z: _one_zero_at_most(x, y, z), mpmath.elliprf),
    ("elliprg", lambda x, y, z: x >= 0 and y >= 0 and z >= 0, mpmath.elliprg),
    ("elliprj", lambda x, y, z, p: _one_zero_at_most(x, y, z) and p > 0, mpmath.elliprj),
    ("entr", lambda x: x > 0, lambda x: -x * mpmath.log(x)),
    ("rel_entr", lambda x, y: x > 0 and y > 0, lambda x, y: x * mpmath.log(x / y)),
    ("huber", lambda delta, r: delta >= 0, _huber),
    ("pseudo_huber", lambda delta, r: delta > 0,
     lambda delta, r: delta * delta * (mpmath.sqrt(1 + (r / delta) ** 2) - 1)),
    ("erfinv", lambda y: -1 < y < 1, mpmath.erfinv),
    ("erfcinv", lambda y: 0 < y < 2, _erfcinv),
    ("ndtri", _inside, _ndtri),
    ("ndtri_exp", lambda y: -2000 < y < 0, _ndtri_exp),
    ("exp1", lambda x: x > 0, mpmath.e1),
    ("expi", lambda x: x != 0, mpmath.ei),
    ("expn", lambda n, x: _whole(n) and n >= 0 and x > 0, mpmath.expint),
    ("fresnel", lambda x: True, lambda x: (mpmath.fresnels(x), mpmath.fresnelc(x))),
    ("shichi", lambda x: x != 0, _hyperbolic_integrals),
    ("lambertw", lambda x: x > -mpmath.exp(-1), mpmath.lambertw),
    ("wrightomega", lambda x: True, lambda x: mpmath.lambertw(mpmath.exp(x))),
    ("spence", lambda x: x >= 0, lambda x: mpmath.polylog(2, 1 - x)),
    ("zeta", lambda x, q: x > 1 and q > 0, mpmath.zeta),
    ("zetac", lambda x: x != 1 and abs(x) < 2000, _zetac),
    ("radian", lambda d, m, s: True, lambda d, m, s: (d + m / 60 + s / 3600) * mpmath.pi / 180),
    ("round", lambda x: True, mpmath.nint),
    ("voigt_profile", lambda x, sigma, gamma: sigma > 0 and gamma > 0, _voigt),
)  # fmt: skip
FUNCTIONS: dict[str, Callable[..., Value]] = {name: _within(name, domain, exact) for name, domain, exact in ENTRIES}
