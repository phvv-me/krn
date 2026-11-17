"""Cumulative distribution functions of scipy.special: the binomial, chi-square, F, gamma, negative binomial, Poisson
and Student t distributions, and their complements. Each composes the regularized incomplete gamma and beta functions
of `krn.math` (gammainc, gammaincc, betainc, betaincc) in plain krn code, and keeps scipy's special cases."""

from krn import math
from krn._internals.operation import operation
from krn.types.numbers.floating import fp


@operation
def bdtr[F: fp](k: F, n: F, p: F) -> F:
    """The binomial cumulative distribution: the probability of at most k successes in n trials of probability p, with
    k floored; NaN below k = 0, above n and for p outside [0, 1] (scipy bdtr), and one at k = n."""
    kf = math.floor(k)
    value = math.where(kf >= n, 1.0, math.betaincc(kf + 1.0, n - kf, p))
    return math.where((kf < 0.0) or (kf > n) or (p < 0.0) or (p > 1.0), math.nan, value)


@operation
def bdtrc[F: fp](k: F, n: F, p: F) -> F:
    """The binomial survival function, the probability of more than k successes, with k floored; one below k = 0, NaN
    above n and for p outside [0, 1] (scipy bdtrc), and zero at k = n."""
    kf = math.floor(k)
    value = math.where(kf < 0.0, 1.0, math.where(kf >= n, 0.0, math.betainc(kf + 1.0, n - kf, p)))
    return math.where((kf > n) or (p < 0.0) or (p > 1.0), math.nan, value)


@operation
def chdtr[F: fp](v: F, x: F) -> F:
    """The chi-square cumulative distribution with v degrees of freedom: the gamma CDF of shape v/2 at x/2, and NaN for
    a negative x (scipy chdtr)."""
    return math.where(x < 0.0, math.nan, math.gammainc(v * 0.5, x * 0.5))


@operation
def chdtrc[F: fp](v: F, x: F) -> F:
    """The chi-square survival function with v degrees of freedom, and NaN for a negative x (scipy chdtrc)."""
    return math.where(x < 0.0, math.nan, math.gammaincc(v * 0.5, x * 0.5))


@operation
def fdtr[F: fp](dfn: F, dfd: F, x: F) -> F:
    """The F cumulative distribution with dfn and dfd degrees of freedom at x, the incomplete beta of w = dfn x /
    (dfn x + dfd), and NaN for a negative x or a non-positive dfn or dfd (scipy fdtr). Above w = 1/2 the complement is
    taken from u = 1 - w, which is computed directly, so that a small result keeps its digits."""
    w = 1.0 / (1.0 + dfd / (dfn * x))
    u = dfd / (dfd + dfn * x)
    value = math.where(w <= 0.5, math.betainc(dfn * 0.5, dfd * 0.5, w), math.betaincc(dfd * 0.5, dfn * 0.5, u))
    return math.where((x < 0.0) or (dfn <= 0.0) or (dfd <= 0.0), math.nan, value)


@operation
def fdtrc[F: fp](dfn: F, dfd: F, x: F) -> F:
    """The F survival function with dfn and dfd degrees of freedom at x, and NaN for a negative x or a non-positive dfn
    or dfd (scipy fdtrc). Its branch on w mirrors fdtr: the complement of the beta at w, or the beta at the directly
    computed u."""
    w = 1.0 / (1.0 + dfd / (dfn * x))
    u = dfd / (dfd + dfn * x)
    value = math.where(w <= 0.5, math.betaincc(dfn * 0.5, dfd * 0.5, w), math.betainc(dfd * 0.5, dfn * 0.5, u))
    return math.where((x < 0.0) or (dfn <= 0.0) or (dfd <= 0.0), math.nan, value)


@operation
def gdtr[F: fp](a: F, b: F, x: F) -> F:
    """The gamma cumulative distribution with rate a and shape b at x: the incomplete gamma of shape b at a x, and NaN
    for a negative x (scipy gdtr)."""
    return math.where(x < 0.0, math.nan, math.gammainc(b, a * x))


@operation
def gdtrc[F: fp](a: F, b: F, x: F) -> F:
    """The gamma survival function with rate a and shape b at x, and NaN for a negative x (scipy gdtrc)."""
    return math.where(x < 0.0, math.nan, math.gammaincc(b, a * x))


@operation
def nbdtr[F: fp](k: F, n: F, p: F) -> F:
    """The negative binomial cumulative distribution: the probability of at most k failures before n successes of
    probability p, with k floored; NaN below k = 0 and for a non-positive n (scipy nbdtr)."""
    kf = math.floor(k)
    return math.where((kf < 0.0) or (n <= 0.0), math.nan, math.betainc(n, kf + 1.0, p))


@operation
def nbdtrc[F: fp](k: F, n: F, p: F) -> F:
    """The negative binomial survival function, with k floored; NaN below k = 0 and for a non-positive n (scipy
    nbdtrc)."""
    kf = math.floor(k)
    return math.where((kf < 0.0) or (n <= 0.0), math.nan, math.betainc(kf + 1.0, n, 1.0 - p))


@operation
def pdtr[F: fp](k: F, m: F) -> F:
    """The Poisson cumulative distribution of mean m at k, with k floored; NaN below k = 0 (scipy pdtr)."""
    kf = math.floor(k)
    return math.where(kf < 0.0, math.nan, math.gammaincc(kf + 1.0, m))


@operation
def pdtrc[F: fp](k: F, m: F) -> F:
    """The Poisson survival function of mean m at k, with k floored; NaN below k = 0 (scipy pdtrc)."""
    kf = math.floor(k)
    return math.where(kf < 0.0, math.nan, math.gammainc(kf + 1.0, m))


@operation
def stdtr[F: fp](df: F, t: F) -> F:
    """The Student t cumulative distribution with df degrees of freedom at t, through the incomplete beta of
    df / (df + t**2), and NaN for a non-positive df (scipy stdtr)."""
    p = 0.5 * math.betainc(df * 0.5, df * 0.0 + 0.5, df / (df + t * t))
    return math.where(df <= 0.0, math.nan, math.where(t > 0.0, 1.0 - p, p))
