"""Builds the exact references of the special functions that SciPy alone had, each from its definition in mpmath.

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


class Defined:
    """The definitions in mpmath that the entries name, and the tests of an operand that their domains share."""

    @staticmethod
    def beta_above(a: Exact, b: Exact, x: Exact) -> Exact:
        """The complement 1 - I_x(a, b).

        It is an integral of its own, so a value near zero keeps its digits."""
        return mpmath.betainc(a, b, x, 1, regularized=True)

    @staticmethod
    def beta_below(a: Exact, b: Exact, x: Exact) -> Exact:
        """The regularized incomplete beta function I_x(a, b)."""
        return mpmath.betainc(a, b, 0, x, regularized=True)

    @staticmethod
    def beta_density(a: Exact, b: Exact) -> Callable[[Exact], Exact]:
        return lambda t: mpmath.exp((a - 1) * mpmath.log(t) + (b - 1) * mpmath.log1p(-t)) / mpmath.beta(a, b)

    @staticmethod
    def betainccinv(a: Exact, b: Exact, y: Exact) -> Exact:
        start = scipy.special.betainccinv(float(a), float(b), float(y))
        density = Defined.beta_density(a, b)
        return Defined.refined(lambda t: Defined.beta_above(a, b, t), lambda t: -density(t), y, start)

    @staticmethod
    def betaincinv(a: Exact, b: Exact, y: Exact) -> Exact:
        start = scipy.special.betaincinv(float(a), float(b), float(y))
        return Defined.refined(lambda t: Defined.beta_below(a, b, t), Defined.beta_density(a, b), y, start)

    @staticmethod
    def boxcox(x: Exact, lmbda: Exact) -> Exact:
        return mpmath.log(x) if lmbda == 0 else mpmath.powm1(x, lmbda) / lmbda

    @staticmethod
    def dawson(x: Exact) -> Exact:
        return mpmath.sqrt(mpmath.pi) / 2 * mpmath.exp(-x * x) * mpmath.erfi(x)

    @staticmethod
    def erfcinv(y: Exact) -> Exact:
        """The inverse of erfc.

        It is the inverse of erf at 1 - y, with the bits a small y needs to survive the difference."""
        with mpmath.workprec(MP.prec + 1100):
            return +mpmath.erfinv(1 - y)

    @staticmethod
    def faddeeva(z: mpmath.mpc) -> mpmath.mpc:
        """w(z) = exp(-z**2) erfc(-iz) in the upper half plane.

        From |z| = 16 it is the asymptotic series (i / (sqrt(pi) z)) sum (2k - 1)!! / (2 z**2)**k, summed to the
        working precision, which its terms pass before they grow again at k near |z|**2. mpmath's erfc of a large
        complex operand keeps too few digits of the real part there: at (2**53, 6) / sqrt(2) it is off in the tenth
        digit at 40 digits."""
        if abs(z) < 16:
            return mpmath.exp(-z * z) * mpmath.erfc(-1j * z)
        total, term, order = mpmath.mpc(1), mpmath.mpc(1), 1
        while abs(term) > mpmath.mpf(2) ** -(MP.prec + 16):
            term *= (2 * order - 1) / (2 * z * z)
            total += term
            order += 1
        return 1j / (mpmath.sqrt(mpmath.pi) * z) * total

    @staticmethod
    def gamma_density(a: Exact) -> Callable[[Exact], Exact]:
        return lambda t: mpmath.exp((a - 1) * mpmath.log(t) - t - mpmath.loggamma(a))

    @staticmethod
    def gammainccinv(a: Exact, y: Exact) -> Exact:
        start = scipy.special.gammainccinv(float(a), float(y))
        density = Defined.gamma_density(a)
        return Defined.refined(lambda t: Defined.upper(a, t), lambda t: -density(t), y, start)

    @staticmethod
    def gammaincinv(a: Exact, y: Exact) -> Exact:
        start = scipy.special.gammaincinv(float(a), float(y))
        return Defined.refined(lambda t: Defined.lower(a, t), Defined.gamma_density(a), y, start)

    @staticmethod
    def has_one_zero_at_most(*values: Exact) -> bool:
        return all(value >= 0 for value in values) and sum(value == 0 for value in values) <= 1

    @staticmethod
    def huber(delta: Exact, r: Exact) -> Exact:
        size = abs(r)
        return r * r / 2 if size <= delta else delta * (size - delta / 2)

    @staticmethod
    def hyperbolic_integrals(x: Exact) -> tuple[Exact, Exact]:
        """Shi and Chi of x.

        Shi is odd and Chi is even, as SciPy has them for a negative x, where mpmath's Chi is complex."""
        size = abs(x)
        return mpmath.sign(x) * mpmath.shi(size), mpmath.chi(size)

    @staticmethod
    def inv_boxcox(y: Exact, lmbda: Exact) -> Exact:
        return mpmath.exp(y) if lmbda == 0 else mpmath.exp(mpmath.log1p(lmbda * y) / lmbda)

    @staticmethod
    def inv_boxcox1p(y: Exact, lmbda: Exact) -> Exact:
        return mpmath.expm1(y) if lmbda == 0 else mpmath.expm1(mpmath.log1p(lmbda * y) / lmbda)

    @staticmethod
    def is_inside(y: Exact) -> bool:
        return 0 < y < 1

    @staticmethod
    def is_probability(p: Exact) -> bool:
        return 0 <= p <= 1

    @staticmethod
    def is_whole(value: Exact) -> bool:
        return value == mpmath.floor(value)

    @staticmethod
    def jacobi(u: Exact, m: Exact) -> tuple[Exact, Exact, Exact, Exact]:
        """sn, cn, dn and the amplitude of u at the parameter m in [0, 1].

        The amplitude is asin(sn) carried over the half periods, which the quarter period K counts."""
        sine = mpmath.ellipfun("sn", u, m=m)
        turns = mpmath.mpf(0) if m == 1 else mpmath.nint(u / (2 * mpmath.ellipk(m)))
        amplitude = turns * mpmath.pi + (-1) ** int(turns) * mpmath.asin(sine)
        return sine, mpmath.ellipfun("cn", u, m=m), mpmath.ellipfun("dn", u, m=m), amplitude

    @staticmethod
    def lower(a: Exact, x: Exact) -> Exact:
        """The regularized lower incomplete gamma function P(a, x)."""
        return mpmath.gammainc(a, 0, x, regularized=True)

    @staticmethod
    def ndtri(p: Exact) -> Exact:
        with mpmath.workprec(MP.prec + 1100):
            return +(mpmath.sqrt(2) * mpmath.erfinv(2 * p - 1))

    @staticmethod
    def ndtri_exp(y: Exact) -> Exact:
        """The normal quantile of exp(y) for y in (-2000, 0).

        exp(y) needs bits beside one that grow with -y, so a y past the bound keeps SciPy's value."""
        with mpmath.workprec(MP.prec + int(1.5 * abs(y)) + 64):
            return +(mpmath.sqrt(2) * mpmath.erfinv(2 * mpmath.exp(y) - 1))

    @staticmethod
    def refined(value: Callable[[Exact], Exact], slope: Callable[[Exact], Exact], wanted: Exact, start: float) -> Exact:
        """The root of value(t) = wanted from SciPy's float64 `start`.

        It takes 4 Newton steps in mpmath: each doubles the digits, so a start good to 10 digits ends past the working
        precision. A start that is no finite positive number is the library's answer at an edge and is kept."""
        root = mpmath.mpf(start)
        if not mpmath.isfinite(root) or root <= 0:
            return root
        for _ in range(4):
            root -= (value(root) - wanted) / slope(root)
        return root

    @staticmethod
    def student(df: Exact, t: Exact) -> Exact:
        """Student's distribution with df degrees of freedom at t.

        It is the incomplete beta function of its tail."""
        tail = Defined.beta_below(df / 2, HALF, df / (df + t * t)) / 2
        return 1 - tail if t > 0 else tail

    @staticmethod
    def upper(a: Exact, x: Exact) -> Exact:
        """The regularized upper incomplete gamma function Q(a, x)."""
        return mpmath.gammainc(a, x, mpmath.inf, regularized=True)

    @staticmethod
    def voigt(x: Exact, sigma: Exact, gamma: Exact) -> Exact:
        """The Voigt profile: the real part of the Faddeeva function at (x + i gamma) / (sigma sqrt(2))."""
        with mpmath.workprec(MP.prec + 128):
            z = mpmath.mpc(x, gamma) / (sigma * mpmath.sqrt(2))
            return +(Defined.faddeeva(z).real / (sigma * mpmath.sqrt(2 * mpmath.pi)))

    @staticmethod
    def zetac(x: Exact) -> Exact:
        """zeta(x) - 1 for |x| < 2000.

        The difference loses bits where zeta is near one, and they grow with x."""
        with mpmath.workprec(MP.prec + int(max(x, 0)) + 32):
            return +(mpmath.zeta(x) - 1)


# SciPy's name, the domain where the definition is used, and the definition in mpmath
ENTRIES: tuple[tuple[str, Callable[..., bool], Callable[..., Value]], ...] = (
    ("agm", lambda a, b: a > 0 and b > 0, mpmath.agm),
    ("beta", lambda a, b: a > 0 and b > 0, mpmath.beta),
    ("betainc", lambda a, b, x: a > 0 and b > 0 and Defined.is_probability(x), Defined.beta_below),
    ("betaincc", lambda a, b, x: a > 0 and b > 0 and Defined.is_probability(x), Defined.beta_above),
    ("betaincinv", lambda a, b, y: a > 0 and b > 0 and Defined.is_inside(y), Defined.betaincinv),
    ("betainccinv", lambda a, b, y: a > 0 and b > 0 and Defined.is_inside(y), Defined.betainccinv),
    (
        "bdtr",
        lambda k, n, p: Defined.is_whole(k) and Defined.is_whole(n) and 0 <= k < n and Defined.is_probability(p),
        lambda k, n, p: Defined.beta_above(k + 1, n - k, p),
    ),
    (
        "bdtrc",
        lambda k, n, p: Defined.is_whole(k) and Defined.is_whole(n) and 0 <= k < n and Defined.is_probability(p),
        lambda k, n, p: Defined.beta_below(k + 1, n - k, p),
    ),
    (
        "nbdtr",
        lambda k, n, p: Defined.is_whole(k) and k >= 0 and n > 0 and Defined.is_probability(p),
        lambda k, n, p: Defined.beta_below(n, k + 1, p),
    ),
    (
        "nbdtrc",
        lambda k, n, p: Defined.is_whole(k) and k >= 0 and n > 0 and Defined.is_probability(p),
        lambda k, n, p: Defined.beta_above(n, k + 1, p),
    ),
    ("pdtr", lambda k, m: Defined.is_whole(k) and k >= 0 and m >= 0, lambda k, m: Defined.upper(k + 1, m)),
    ("pdtrc", lambda k, m: Defined.is_whole(k) and k >= 0 and m >= 0, lambda k, m: Defined.lower(k + 1, m)),
    (
        "fdtr",
        lambda dfn, dfd, x: dfn > 0 and dfd > 0 and x >= 0,
        lambda dfn, dfd, x: Defined.beta_below(dfn / 2, dfd / 2, dfn * x / (dfd + dfn * x)),
    ),
    (
        "fdtrc",
        lambda dfn, dfd, x: dfn > 0 and dfd > 0 and x >= 0,
        lambda dfn, dfd, x: Defined.beta_above(dfn / 2, dfd / 2, dfn * x / (dfd + dfn * x)),
    ),
    ("gdtr", lambda a, b, x: a > 0 and b > 0 and x >= 0, lambda a, b, x: Defined.lower(b, a * x)),
    ("gdtrc", lambda a, b, x: a > 0 and b > 0 and x >= 0, lambda a, b, x: Defined.upper(b, a * x)),
    ("stdtr", lambda df, t: df > 0, Defined.student),
    ("gammainc", lambda a, x: a > 0 and x >= 0, Defined.lower),
    ("gammaincc", lambda a, x: a > 0 and x >= 0, Defined.upper),
    ("gammaincinv", lambda a, y: a > 0 and Defined.is_inside(y), Defined.gammaincinv),
    ("gammainccinv", lambda a, y: a > 0 and Defined.is_inside(y), Defined.gammainccinv),
    ("binom", lambda n, k: 0 <= k <= n, mpmath.binomial),
    ("comb", lambda n, k: 0 <= k <= n, mpmath.binomial),
    ("perm", lambda n, k: 0 <= k <= n, lambda n, k: mpmath.gamma(n + 1) / mpmath.gamma(n - k + 1)),
    ("factorial", lambda n: n >= 0, mpmath.factorial),
    ("poch", lambda x, m: x > 0 and x + m > 0, mpmath.rf),
    ("polygamma", lambda n, x: Defined.is_whole(n) and n >= 0 and x > 0, mpmath.polygamma),
    ("boxcox", lambda x, lmbda: x > 0, Defined.boxcox),
    ("boxcox1p", lambda x, lmbda: x > -1, lambda x, lmbda: Defined.boxcox(1 + x, lmbda) if lmbda else mpmath.log1p(x)),
    ("inv_boxcox", lambda y, lmbda: lmbda * y > -1, Defined.inv_boxcox),
    ("inv_boxcox1p", lambda y, lmbda: lmbda * y > -1, Defined.inv_boxcox1p),
    ("powm1", lambda x, y: x > 0, mpmath.powm1),
    ("dawsn", lambda x: True, Defined.dawson),
    ("ellipeinc", lambda phi, m: m < 1, mpmath.ellipe),
    ("ellipkinc", lambda phi, m: m < 1, mpmath.ellipf),
    ("ellipkm1", lambda p: 0 < p <= 1, lambda p: mpmath.ellipk(1 - p)),
    ("ellipj", lambda u, m: Defined.is_probability(m), Defined.jacobi),
    ("elliprc", lambda x, y: x >= 0 and y > 0, mpmath.elliprc),
    ("elliprd", lambda x, y, z: Defined.has_one_zero_at_most(x, y) and z > 0, mpmath.elliprd),
    ("elliprf", lambda x, y, z: Defined.has_one_zero_at_most(x, y, z), mpmath.elliprf),
    ("elliprg", lambda x, y, z: x >= 0 and y >= 0 and z >= 0, mpmath.elliprg),
    ("elliprj", lambda x, y, z, p: Defined.has_one_zero_at_most(x, y, z) and p > 0, mpmath.elliprj),
    ("entr", lambda x: x > 0, lambda x: -x * mpmath.log(x)),
    ("rel_entr", lambda x, y: x > 0 and y > 0, lambda x, y: x * mpmath.log(x / y)),
    ("huber", lambda delta, r: delta >= 0, Defined.huber),
    (
        "pseudo_huber",
        lambda delta, r: delta > 0,
        lambda delta, r: delta * delta * (mpmath.sqrt(1 + (r / delta) ** 2) - 1),
    ),
    ("erfinv", lambda y: -1 < y < 1, mpmath.erfinv),
    ("erfcinv", lambda y: 0 < y < 2, Defined.erfcinv),
    ("ndtri", Defined.is_inside, Defined.ndtri),
    ("ndtri_exp", lambda y: -2000 < y < 0, Defined.ndtri_exp),
    ("exp1", lambda x: x > 0, mpmath.e1),
    ("expi", lambda x: x != 0, mpmath.ei),
    ("expn", lambda n, x: Defined.is_whole(n) and n >= 0 and x > 0, mpmath.expint),
    ("fresnel", lambda x: True, lambda x: (mpmath.fresnels(x), mpmath.fresnelc(x))),
    ("shichi", lambda x: x != 0, Defined.hyperbolic_integrals),
    ("lambertw", lambda x: x > -mpmath.exp(-1), mpmath.lambertw),
    ("wrightomega", lambda x: True, lambda x: mpmath.lambertw(mpmath.exp(x))),
    ("spence", lambda x: x >= 0, lambda x: mpmath.polylog(2, 1 - x)),
    ("zeta", lambda x, q: x > 1 and q > 0, mpmath.zeta),
    ("zetac", lambda x: x != 1 and abs(x) < 2000, Defined.zetac),
    ("radian", lambda d, m, s: True, lambda d, m, s: (d + m / 60 + s / 3600) * mpmath.pi / 180),
    ("round", lambda x: True, mpmath.nint),
    ("voigt_profile", lambda x, sigma, gamma: sigma > 0 and gamma > 0, Defined.voigt),
)


def _within(name: str, domain: Callable[..., bool], exact: Callable[..., Value]) -> Callable[..., Value]:
    """`exact` for finite operands inside `domain`, and SciPy's value of `name` for any other."""
    library = getattr(scipy.special, name)

    def decided(*operands: Exact, **_: int) -> Value:
        if all(mpmath.isfinite(operand) for operand in operands) and domain(*operands):
            return exact(*operands)
        with np.errstate(all="ignore"):
            found = library(*[float(operand) for operand in operands])
        each = found if isinstance(found, tuple) else (found,)
        lifted = tuple(mpmath.mpf(float(item)) for item in each)
        return lifted if isinstance(found, tuple) else lifted[0]

    return decided


def special_references() -> dict[str, Callable[..., Value]]:
    """The reference of each function of `ENTRIES`, by its name."""
    return {name: _within(name, domain, exact) for name, domain, exact in ENTRIES}
