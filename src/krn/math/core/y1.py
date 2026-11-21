from ... import math
from ..._internals.forms import Unary
from ..._internals.operation import operation
from ...frontend.kernel import kernel
from ...types.numbers.floating import fp
from .j1 import j1


@kernel
def _y1_ratio_1[F: fp](y: F) -> F:
    """P1(y) / Q1(y) of Boost's Y1 on (0, 4] (Xiaogang Zhang, 2006, Boost Software License 1.0; coefficients from
    boost/math/special_functions/detail/bessel_y1.hpp), with y = x**2, ascending coefficients."""
    p = math.polyval(
        y,
        (
            4.0535726612579544093e13,
            5.4708611716525426053e12,
            -3.7595974497819597599e11,
            7.2144548214502560419e9,
            -5.9157479997408395984e7,
            2.2157953222280260820e5,
            -3.1714424660046133456e2,
        ),
    )
    q = math.polyval(
        y,
        (
            3.0737873921079286084e14,
            4.1272286200406461981e12,
            2.7800352738690585613e10,
            1.2250435122182963220e8,
            3.8136470753052572164e5,
            8.2079908168393867438e2,
            1.0,
        ),
    )
    return p / q


@kernel
def _y1_ratio_2[F: fp](y: F) -> F:
    """P2(y) / Q2(y) of Boost's Y1 on (4, 8] (same source and licence as _y1_ratio_1)."""
    p = math.polyval(
        y,
        (
            1.1514276357909013326e19,
            -5.6808094574724204577e18,
            -2.3638408497043134724e16,
            4.0686275289804744814e15,
            -5.9530713129741981618e13,
            3.7453673962438488783e11,
            -1.1957961912070617006e9,
            1.9153806858264202986e6,
            -1.2337180442012953128e3,
        ),
    )
    q = math.polyval(
        y,
        (
            5.3321844313316185697e20,
            5.6968198822857178911e18,
            3.0837179548112881950e16,
            1.1187010065856971027e14,
            3.0221766852960403645e11,
            6.3550318087088919566e8,
            1.0453748201934079734e6,
            1.2855164849321609336e3,
            1.0,
        ),
    )
    return p / q


@kernel
def _y1_hankel_rc[F: fp](t: F) -> F:
    """PC(t) / QC(t) of Boost's Y1 for x above 8, with t = (8 / x)**2 (same source and licence)."""
    p = math.polyval(
        t,
        (
            -4.4357578167941278571e6,
            -9.9422465050776411957e6,
            -6.6033732483649391093e6,
            -1.5235293511811373833e6,
            -1.0982405543459346727e5,
            -1.6116166443246101165e3,
        ),
    )
    q = math.polyval(
        t,
        (
            -4.4357578167941278568e6,
            -9.9341243899345856590e6,
            -6.5853394797230870728e6,
            -1.5118095066341608816e6,
            -1.0726385991103820119e5,
            -1.4550094401904961825e3,
            1.0,
        ),
    )
    return p / q


@kernel
def _y1_hankel_rs[F: fp](t: F) -> F:
    """PS(t) / QS(t) of Boost's Y1 for x above 8, with t = (8 / x)**2 (same source and licence)."""
    p = math.polyval(
        t,
        (
            3.3220913409857223519e4,
            8.5145160675335701966e4,
            6.6178836581270835179e4,
            1.8494262873223866797e4,
            1.7063754290207680021e3,
            3.5265133846636032186e1,
        ),
    )
    q = math.polyval(
        t,
        (
            7.0871281941028743574e5,
            1.8194580422439972989e6,
            1.4194606696037208929e6,
            4.0029443582266975117e5,
            3.7890229745772202641e4,
            8.6383677696049909675e2,
            1.0,
        ),
    )
    return p / q


@Unary
@operation
def y1[F: fp](x: F) -> F:
    """The Bessel function of the second kind of order 1: -infinity at zero, NaN below zero, and NaN at infinity (scipy
    y1). Boost.Math's rational approximations on (0, 4] and (4, 8] with the J1 term, and its Hankel form above 8
    (Xiaogang Zhang, 2006, Boost Software License 1.0; the coefficients are those of Boost's bessel_y1.hpp, ported as
    literals).

    Approximate, measured on apple_m4 over a dense grid of float32 values: within the larger of 4 ulp of the value and
    2e-6 absolute. Below magnitude 1 the worst absolute error is 3.8e-7 (on (4, 8], the rational branch), and the worst
    ulp error is 3.1 where the value is at least 1. The 2e-6 floor is 5 times the largest error measured below magnitude
    1 on Apple and neon. Not measured beyond |x| = 1e6.
    """
    j = j1(x)
    z = 2.0 * j / math.pi
    f1 = (x + 2.1971413260310170351) * ((x - 2.1953125) - 0.0018288260310170351490)
    f2 = (x + 5.4296810407941351328) * ((x - 5.4296875) + 6.4592058648672279948e-6)
    v1 = z * math.log(x / 2.1971413260310170351) + f1 * (_y1_ratio_1(x * x) / x)
    v2 = z * math.log(x / 5.4296810407941351328) + f2 * (_y1_ratio_2(x * x) / x)
    t = (8.0 / x) * (8.0 / x)
    sx = math.sin(x)
    cx = math.cos(x)
    v3 = 0.5641895835477563 / math.sqrt(x) * ((8.0 / x) * _y1_hankel_rs(t) * (sx - cx) - _y1_hankel_rc(t) * (sx + cx))
    value = math.where(x <= 4.0, v1, math.where(x <= 8.0, v2, v3))
    return math.where(x < 0.0, math.nan, math.where(x == 0.0, -math.inf, value))
