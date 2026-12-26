"""The coefficients are Boost's (Xiaogang Zhang, 2006, Boost Software License 1.0, bessel_y0.hpp), ascending: P / Q in
x**2 on (0, 3], (3, 5.5] and (5.5, 8], and in (8 / x)**2 past 8 for the cosine and the sine of Hankel's form."""

from ._base import Unary, fp, math, operation
from .j0 import j0

INVERSE_ROOT_PI = 0.5641895835477563
P_COS = (
    2.2779090197304684302e4,
    4.1345386639580765797e4,
    2.1170523380864944322e4,
    3.4806486443249270347e3,
    1.5376201909008354296e2,
    8.8961548424210455236e-1,
)
P_FAR = (
    -8.0728726905150210443e15,
    6.7016641869173237784e14,
    -1.2829912364088687306e11,
    -1.9363051266772083678e11,
    2.1958827170518100757e9,
    -1.0085539923498211426e7,
    2.1363534169313901632e4,
    -1.7439661319197499338e1,
)
P_MIDDLE = (
    -2.2213976967566192242e13,
    -5.5107435206722644429e11,
    4.3600098638603061642e10,
    -6.9590439394619619534e8,
    4.6905288611678631510e6,
    -1.4566865832663635920e4,
    1.7427031242901594547e1,
)
P_NEAR = (
    1.0723538782003176831e11,
    -8.3716255451260504098e9,
    2.0422274357376619816e8,
    -2.1287548474401797963e6,
    1.0102532948020907590e4,
    -1.8402381979244993524e1,
)
P_SIN = (
    -8.9226600200800094098e1,
    -1.8591953644342993800e2,
    -1.1183429920482737611e2,
    -2.2300261666214198472e1,
    -1.2441026745835638459e0,
    -8.8033303048680751817e-3,
)
Q_COS = (
    2.2779090197304684318e4,
    4.1370412495510416640e4,
    2.1215350561880115730e4,
    3.5028735138235608207e3,
    1.5711159858080893649e2,
    1.0,
)
Q_FAR = (
    3.4563724628846457519e17,
    3.9272425569640309819e15,
    2.2598377924042897629e13,
    8.6926121104209825246e10,
    2.4727219475672302327e8,
    5.3924739209768057030e5,
    8.7903362168128450017e2,
    1.0,
)
Q_MIDDLE = (
    4.3386146580707264428e14,
    5.4266824419412347550e12,
    3.4015103849971240096e10,
    1.3960202770986831075e8,
    4.0669982352539552018e5,
    8.3030857612070288823e2,
    1.0,
)
Q_NEAR = (
    5.8873865738997033405e11,
    8.1617187777290363573e9,
    5.5662956624278251596e7,
    2.3889393209447253406e5,
    6.6475986689240190091e2,
    1.0,
)
Q_SIN = (
    5.7105024128512061905e3,
    1.1951131543434613647e4,
    7.2642780169211018836e3,
    1.4887231232283756582e3,
    9.0593769594993125859e1,
    1.0,
)
ZERO_1 = 0.8935769662791675
ZERO_2 = 3.9576784193148578684
ZERO_3 = 7.0860510603017726976


@Unary
@operation
def y0[F: fp](x: F) -> F:
    """The Bessel function of the second kind of order 0: -infinity at zero, NaN below zero, and NaN at infinity (scipy
    y0)."""
    j = j0(x)
    z = 2.0 * j / math.pi
    square, t = x * x, (8.0 / x) * (8.0 / x)
    near = math.poly(square, P_NEAR) / math.poly(square, Q_NEAR)
    middle = math.poly(square, P_MIDDLE) / math.poly(square, Q_MIDDLE)
    far = math.poly(square, P_FAR) / math.poly(square, Q_FAR)
    cosine = math.poly(t, P_COS) / math.poly(t, Q_COS)
    sine = math.poly(t, P_SIN) / math.poly(t, Q_SIN)
    f1 = (x + ZERO_1) * ((x - 0.890625) - 0.0029519662791675215849)
    f2 = (x + ZERO_2) * ((x - 3.9570312500) - 6.4716931485786837568e-4)
    f3 = (x + ZERO_3) * ((x - 7.0859375000) - 1.1356030177269762362e-4)
    first = z * math.log(x / ZERO_1) + f1 * near
    second = z * math.log(x / ZERO_2) + f2 * middle
    third = z * math.log(x / ZERO_3) + f3 * far
    sx = math.sin(x)
    cx = math.cos(x)
    tail = INVERSE_ROOT_PI / math.sqrt(x) * (cosine * (sx - cx) + (8.0 / x) * sine * (cx + sx))
    value = first if x <= 3.0 else second if x <= 5.5 else third if x <= 8.0 else tail
    return math.where(x < 0.0, math.nan, math.where(x == 0.0, -math.inf, value))
