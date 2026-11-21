from ... import math
from ..._internals.forms import Unary
from ..._internals.operation import operation
from ...frontend.kernel import kernel
from ...types.numbers.floating import fp
from .j0 import j0


@kernel
def _y0_ratio_1[F: fp](y: F) -> F:
    """P1(y) / Q1(y) of Boost's Y0 on (0, 3] (Xiaogang Zhang, 2006, Boost Software License 1.0; coefficients from
    boost/math/special_functions/detail/bessel_y0.hpp), with y = x**2, ascending coefficients."""
    p = math.polyval(
        y,
        (
            1.0723538782003176831e11,
            -8.3716255451260504098e9,
            2.0422274357376619816e8,
            -2.1287548474401797963e6,
            1.0102532948020907590e4,
            -1.8402381979244993524e1,
        ),
    )
    q = math.polyval(
        y,
        (
            5.8873865738997033405e11,
            8.1617187777290363573e9,
            5.5662956624278251596e7,
            2.3889393209447253406e5,
            6.6475986689240190091e2,
            1.0,
        ),
    )
    return p / q


@kernel
def _y0_ratio_2[F: fp](y: F) -> F:
    """P2(y) / Q2(y) of Boost's Y0 on (3, 5.5] (same source and licence as _y0_ratio_1)."""
    p = math.polyval(
        y,
        (
            -2.2213976967566192242e13,
            -5.5107435206722644429e11,
            4.3600098638603061642e10,
            -6.9590439394619619534e8,
            4.6905288611678631510e6,
            -1.4566865832663635920e4,
            1.7427031242901594547e1,
        ),
    )
    q = math.polyval(
        y,
        (
            4.3386146580707264428e14,
            5.4266824419412347550e12,
            3.4015103849971240096e10,
            1.3960202770986831075e8,
            4.0669982352539552018e5,
            8.3030857612070288823e2,
            1.0,
        ),
    )
    return p / q


@kernel
def _y0_ratio_3[F: fp](y: F) -> F:
    """P3(y) / Q3(y) of Boost's Y0 on (5.5, 8] (same source and licence as _y0_ratio_1)."""
    p = math.polyval(
        y,
        (
            -8.0728726905150210443e15,
            6.7016641869173237784e14,
            -1.2829912364088687306e11,
            -1.9363051266772083678e11,
            2.1958827170518100757e9,
            -1.0085539923498211426e7,
            2.1363534169313901632e4,
            -1.7439661319197499338e1,
        ),
    )
    q = math.polyval(
        y,
        (
            3.4563724628846457519e17,
            3.9272425569640309819e15,
            2.2598377924042897629e13,
            8.6926121104209825246e10,
            2.4727219475672302327e8,
            5.3924739209768057030e5,
            8.7903362168128450017e2,
            1.0,
        ),
    )
    return p / q


@kernel
def _y0_hankel_rc[F: fp](t: F) -> F:
    """PC(t) / QC(t) of Boost's Y0 for x above 8, with t = (8 / x)**2 (same source and licence)."""
    p = math.polyval(
        t,
        (
            2.2779090197304684302e4,
            4.1345386639580765797e4,
            2.1170523380864944322e4,
            3.4806486443249270347e3,
            1.5376201909008354296e2,
            8.8961548424210455236e-1,
        ),
    )
    q = math.polyval(
        t,
        (
            2.2779090197304684318e4,
            4.1370412495510416640e4,
            2.1215350561880115730e4,
            3.5028735138235608207e3,
            1.5711159858080893649e2,
            1.0,
        ),
    )
    return p / q


@kernel
def _y0_hankel_rs[F: fp](t: F) -> F:
    """PS(t) / QS(t) of Boost's Y0 for x above 8, with t = (8 / x)**2 (same source and licence)."""
    p = math.polyval(
        t,
        (
            -8.9226600200800094098e1,
            -1.8591953644342993800e2,
            -1.1183429920482737611e2,
            -2.2300261666214198472e1,
            -1.2441026745835638459e0,
            -8.8033303048680751817e-3,
        ),
    )
    q = math.polyval(
        t,
        (
            5.7105024128512061905e3,
            1.1951131543434613647e4,
            7.2642780169211018836e3,
            1.4887231232283756582e3,
            9.0593769594993125859e1,
            1.0,
        ),
    )
    return p / q


@Unary
@operation
def y0[F: fp](x: F) -> F:
    """The Bessel function of the second kind of order 0: -infinity at zero, NaN below zero, and NaN at infinity (scipy
    y0). Boost.Math's rational approximations on (0, 3], (3, 5.5], (5.5, 8] with the J0 term, and its Hankel form
    above 8 (Xiaogang Zhang, 2006, Boost Software License 1.0; the coefficients are those of Boost's bessel_y0.hpp,
    ported as literals).

    Approximate, measured on apple_m4 over a dense grid of float32 values: within the larger of 4 ulp of the value and
    2e-6 absolute. Below magnitude 1 the worst absolute error is 1.2e-7 (on (0, 3]), and the worst ulp error is 2.7
    where the value is at least 1. The 2e-6 floor is 5 times the largest error measured below magnitude 1 on Apple and
    neon; the floor is needed because sm_86 rounds differently and y0 read 6.1e-8 off scipy at -0.228 (a value below 1,
    where only the floor applies). Not measured beyond |x| = 1e6.
    """
    j = j0(x)
    z = 2.0 * j / math.pi
    f1 = (x + 0.8935769662791675) * ((x - 0.890625) - 0.0029519662791675215849)
    f2 = (x + 3.9576784193148578684) * ((x - 3.9570312500) - 6.4716931485786837568e-4)
    f3 = (x + 7.0860510603017726976) * ((x - 7.0859375000) - 1.1356030177269762362e-4)
    v1 = z * math.log(x / 0.8935769662791675) + f1 * _y0_ratio_1(x * x)
    v2 = z * math.log(x / 3.9576784193148578684) + f2 * _y0_ratio_2(x * x)
    v3 = z * math.log(x / 7.0860510603017726976) + f3 * _y0_ratio_3(x * x)
    t = (8.0 / x) * (8.0 / x)
    sx = math.sin(x)
    cx = math.cos(x)
    v4 = 0.5641895835477563 / math.sqrt(x) * (_y0_hankel_rc(t) * (sx - cx) + (8.0 / x) * _y0_hankel_rs(t) * (cx + sx))
    value = math.where(x <= 3.0, v1, math.where(x <= 5.5, v2, math.where(x <= 8.0, v3, v4)))
    return math.where(x < 0.0, math.nan, math.where(x == 0.0, -math.inf, value))
