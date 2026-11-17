"""Modified Bessel functions of the first kind of orders 0 and 1 (i0, i0e, i1, i1e) of scipy.special, composed in plain
krn code: positive power series on [0, 8], Cephes' Chebyshev fits of the scaled functions above 8, and the unscaled
value rebuilt by e**|x|. Each keeps scipy's special cases."""

from krn import math
from krn._internals.forms import Binary, Unary
from krn._internals.operation import operation, specialize
from krn.compiler.dtypes import F16
from krn.facts.targets import Target
from krn.frontend.kernel import kernel
from krn.types import f32, i32
from krn.types.numbers.floating import fp


@kernel
def _i0_series[F: fp](x: F) -> F:
    """I0(x) = sum of (x**2/4)**k / (k!)**2 over k, for 0 at most x at most 8, where every term is positive; 30 terms
    are below the last bit of double at 8. Each term is the last times x**2/4 over k**2, so no intermediate exceeds the
    peak term. The square x * x rounds, which shifts x**2/4 by its exact residual; the sum adds that shift times its
    derivative, the sum over k of the term before step k divided by k."""
    square = x * x
    residual = math.fma(x, x, -square) * 0.25
    quarter = square * 0.25
    term = x * 0.0 + 1.0
    total = x * 0.0 + 1.0
    slope = x * 0.0
    for k in range(1, 30):
        slope = slope + term / k
        term = term * (quarter / (k * k))
        total = total + term
    return total + residual * slope


@kernel
def _i_scaled_asymptotic[F: fp](x: F, mu: F) -> F:
    """e**-x I_nu(x) for x above 88, with mu = 4 nu**2: (1 / sqrt(2 pi x)) times the sum over k of the k-th term of the
    expansion, whose ratio to the term before is ((2k-1)**2 - mu) / (8 k x), 25 terms."""
    term = x * 0.0 + 1.0
    total = x * 0.0 + 1.0
    for k in range(1, 26):
        term = term * (mu * -1.0 + (2 * k - 1) * (2 * k - 1)) / (8 * k) / x
        total = total + term
    return total / math.sqrt(x) / 2.5066282746310005


@kernel
def _i0e_chebyshev[F: fp](x: F) -> F:
    """e**-x I0(x) on (8, 88], from Cephes' i0.c: sqrt(x) e**-x I0(x) is a Chebyshev series in t = 16 / x - 1 on
    [-1, 1), with its 25 coefficients and the constant term halved; the series is divided by sqrt(x)."""
    return math.chebval(
        16.0 / x - 1.0,
        (
            0.4022452055070544,
            3.36911647825569408990e-3,
            6.88975834691682398426e-5,
            2.89137052083475648297e-6,
            2.04891858946906374183e-7,
            2.26666899049817806459e-8,
            3.39623202570838634515e-9,
            4.94060238822496958910e-10,
            1.18891471078464383424e-11,
            -3.14991652796324136454e-11,
            -1.32158118404477131188e-11,
            -1.79417853150680611778e-12,
            7.18012445138366623367e-13,
            3.85277838274214270114e-13,
            1.54008621752140982691e-14,
            -4.15056934728722208663e-14,
            -9.55484669882830764870e-15,
            3.81168066935262242075e-15,
            1.77256013305652638360e-15,
            -3.42548561967721913462e-16,
            -2.82762398051658348494e-16,
            3.46122286769746109310e-17,
            4.46562142029675999901e-17,
            -4.83050448594418207126e-18,
            -7.23318048787475395456e-18,
        ),
    ) / math.sqrt(x)


@kernel
def _i0e_above_8[F: fp](x: F) -> F:
    """e**-x I0(x) above 8: the Chebyshev fit up to 88, and the asymptotic expansion beyond, which is accurate to a few
    ulp from 88 up, where the fit's sum near t = -1 rounds to about a unit in float32 (|x| of 1e7)."""
    fit = _i0e_chebyshev(x)
    asymptotic = _i_scaled_asymptotic(x, x * 0.0)
    return math.where(x <= 88.0, fit, asymptotic)


@kernel
def _i1_series[F: fp](x: F) -> F:
    """I1(x) = (x / 2) sum of (x**2/4)**k / (k! (k+1)!) over k, for 0 at most x at most 8, where every term is
    positive; 30 terms are below the last bit of double at 8. The square's rounding is corrected as in _i0_series, with
    the derivative's terms divided by k + 1."""
    square = x * x
    residual = math.fma(x, x, -square) * 0.25
    quarter = square * 0.25
    term = x * 0.5
    total = term
    slope = x * 0.0
    for k in range(1, 30):
        slope = slope + term / (k + 1)
        term = term * (quarter / (k * (k + 1)))
        total = total + term
    return total + residual * slope


@kernel
def _i1e_chebyshev[F: fp](x: F) -> F:
    """e**-x I1(x) on (8, 88], from Cephes' i1.c: sqrt(x) e**-x I1(x) is a Chebyshev series in t = 16 / x - 1 on
    [-1, 1), with its 25 coefficients and the constant term halved; the series is divided by sqrt(x)."""
    return math.chebval(
        16.0 / x - 1.0,
        (
            0.38928811750914005,
            -9.76109749136146840777e-3,
            -1.10588938762623716291e-4,
            -3.88256480887769039346e-6,
            -2.51223623787020892529e-7,
            -2.63146884688951950684e-8,
            -3.83538038596423702205e-9,
            -5.58974346219658380687e-10,
            -1.89749581235054123450e-11,
            3.25260358301548823856e-11,
            1.41258074366137813316e-11,
            2.03562854414708950722e-12,
            -7.19855177624590851209e-13,
            -4.08355111109219731823e-13,
            -2.10154184277266431302e-14,
            4.27244001671195135429e-14,
            1.04202769841288027642e-14,
            -3.81440307243700780478e-15,
            -1.88035477551078244854e-15,
            3.30820231092092828324e-16,
            2.96262899764595013876e-16,
            -3.20952592199342395980e-17,
            -4.65030536848935832153e-17,
            4.41434832307170791151e-18,
            7.51729631084210481353e-18,
        ),
    ) / math.sqrt(x)


@kernel
def _i1e_above_8[F: fp](x: F) -> F:
    """e**-x I1(x) above 8: the Chebyshev fit up to 88, and the asymptotic expansion beyond, which is accurate to a few
    ulp from 88 up, where the fit's sum near t = -1 rounds to about a unit in float32 (|x| of 1e7)."""
    fit = _i1e_chebyshev(x)
    asymptotic = _i_scaled_asymptotic(x, x * 0.0 + 4.0)
    return math.where(x <= 88.0, fit, asymptotic)


@Unary
@operation
def i0e[F: fp](x: F) -> F:
    """The modified Bessel function of order 0, scaled by e**-|x|: even, one at zero, zero at infinity (scipy i0e).

    Approximate, measured on apple_m4 over the float32 study sample: 4.0 ulp (neon 2.5).
    """
    ax = math.abs(x)
    small = math.exp(-ax) * _i0_series(ax)
    large = _i0e_above_8(ax)
    value = math.where(ax <= 8.0, small, large)
    return math.where(ax == math.inf, 0.0, value)


@specialize(i0e, Target, operands=frozenset({F16}))
def _i0e_half[F: fp](x: F) -> F:
    """Half precision computed in float32 and rounded once, so the series and the Chebyshev fit keep their float32
    accuracy."""
    return i0e(x.to(f32)).to(x.dtype)


@Unary
@operation
def i0[F: fp](x: F) -> F:
    """The modified Bessel function of order 0, I0, even, one at zero, infinite from about 91, and NaN at
    infinity (scipy i0). e**|x| is split at 88, so float32 does not overflow before I0 does.

    Approximate, measured on apple_m4 over the float32 study sample: 2.1 ulp (neon 2.1).
    """
    ax = math.abs(x)
    series = _i0_series(ax)
    head = math.where(ax <= 88.0, ax, 88.0)
    above = math.exp(head) * (math.exp(ax - head) * _i0e_above_8(ax))
    value = math.where(ax <= 8.0, series, above)
    return math.where(ax == math.inf, math.nan, value)


@specialize(i0, Target, operands=frozenset({F16}))
def _i0_half[F: fp](x: F) -> F:
    """Half precision computed in float32 and rounded once: I0 leaves a half's range from |x| of about 13."""
    return i0(x.to(f32)).to(x.dtype)


@Unary
@operation
def i1e[F: fp](x: F) -> F:
    """The modified Bessel function of order 1, scaled by e**-|x|: odd, zero at zero and at infinity (scipy i1e).

    Approximate, measured on apple_m4 over the float32 study sample: 3.3 ulp (neon 2.6).
    """
    ax = math.abs(x)
    small = math.exp(-ax) * _i1_series(ax)
    large = _i1e_above_8(ax)
    value = math.where(ax == math.inf, 0.0, math.where(ax <= 8.0, small, large))
    return math.where(x < 0.0, -value, value)


@specialize(i1e, Target, operands=frozenset({F16}))
def _i1e_half[F: fp](x: F) -> F:
    """Half precision computed in float32 and rounded once, so the series and the Chebyshev fit keep their float32
    accuracy."""
    return i1e(x.to(f32)).to(x.dtype)


@Unary
@operation
def i1[F: fp](x: F) -> F:
    """The modified Bessel function of order 1, I1, odd, zero at zero, infinite from about 91, and NaN at
    infinity (scipy i1). e**|x| is split at 88, so float32 does not overflow before I1 does.

    Approximate, measured on apple_m4 over the float32 study sample: 2.6 ulp (neon 2.6).
    """
    ax = math.abs(x)
    series = _i1_series(ax)
    head = math.where(ax <= 88.0, ax, 88.0)
    above = math.exp(head) * (math.exp(ax - head) * _i1e_above_8(ax))
    value = math.where(ax == math.inf, math.nan, math.where(ax <= 8.0, series, above))
    return math.where(x < 0.0, -value, value)


@specialize(i1, Target, operands=frozenset({F16}))
def _i1_half[F: fp](x: F) -> F:
    """Half precision computed in float32 and rounded once: I1 leaves a half's range from |x| of about 13."""
    return i1(x.to(f32)).to(x.dtype)


@kernel
def _j0_series[F: fp](x: F) -> F:
    """J0(x) by its power series, for 0 at most x at most 2, where the alternating terms cost about one digit: the term
    ratio is -(x**2/4) over k**2. Below 2 it is closer to the last digit than the zero factored form, which matters
    for y0, whose zero at 0.89 magnifies the error of J0 there."""
    quarter = x * x * 0.25
    term = x * 0.0 + 1.0
    total = x * 0.0 + 1.0
    for k in range(1, 25):
        term = term * (-quarter / (k * k))
        total = total + term
    return total


@kernel
def _j1_series[F: fp](x: F) -> F:
    """J1(x) by its power series, for 0 at most x at most 3, where the alternating terms cost about one digit: the term
    ratio is -(x**2/4) over k (k + 1). Kept below 3 for the same reason as _j0_series, since y1 has a zero at 2.197."""
    quarter = x * x * 0.25
    term = x * 0.0 + 1.0
    total = x * 0.0 + 1.0
    for k in range(1, 25):
        term = term * (-quarter / (k * (k + 1)))
        total = total + term
    return x * 0.5 * total


@kernel
def _j0_zeros[F: fp](x: F) -> F:
    """J0(x) for 0 at most x at most 8, with its zeros at 2.4048 and 5.5201 factored out exactly: J0 = (z - Z1)(z - Z2)
    R(z) with z = x**2, and R(z) = G(z) / (z + 4) for a Chebyshev series G of degree 14 on [0, 64], which is accurate to
    about 1e-15. The rounding of x * x is carried as zerr, and each zero is split into a head with 24 bits, whose
    difference from z is exact, and a tail, so the factors stay exact next to the zeros."""
    z = x * x
    zerr = math.fma(x, x, -z)
    near = ((z - 5.783185958862305) - 4.084479833675995e-09 + zerr) * (
        (z - 30.471261978149414) - 3.655126723365782e-07 + zerr
    )
    g = math.chebval(
        (z - 32.0) / 32.0,
        (
            0.029717771789812945,
            -0.016762078625468028,
            -0.013385722508776303,
            0.008118529155052245,
            -0.0019651247140134638,
            0.0002821130444124731,
            -2.7513450125655637e-05,
            1.9620923710056126e-06,
            -1.0732170791265363e-07,
            4.658567700847222e-09,
            -1.6467165003782645e-10,
            4.837437004150261e-12,
            -1.2006168997988113e-13,
            2.5522831015505834e-15,
            -4.7011841798928294e-17,
        ),
    )
    return near * g / (z + 4.0)


@kernel
def _j1_zeros[F: fp](x: F) -> F:
    """J1(x) for 0 at most x at most 8, with its zeros at 0, 3.8317 and 7.0156 factored out exactly: J1 = x (z - Z1)
    (z - Z2) R(z) with z = x**2, and R(z) = G(z) / (z + 4) for a Chebyshev series G of degree 14 on [0, 64], which is
    accurate to about 1e-15. The rounding of x * x is carried as zerr, and each zero is split into a head with 24
    bits, whose difference from z is exact, and a tail, so the factors stay exact next to the zeros."""
    z = x * x
    zerr = math.fma(x, x, -z)
    near = ((z - 14.681970596313477) - 4.581041669471978e-08 + zerr) * (
        (z - 49.21845626831055) - 5.3384056795267086e-08 + zerr
    )
    g = math.chebval(
        (z - 32.0) / 32.0,
        (
            0.005057361100911018,
            -0.0009212519137141432,
            -0.002132171389565081,
            0.0008844301444316549,
            -0.00017166730004163482,
            2.0778811604317464e-05,
            -1.7575532204511315e-06,
            1.1081247418784513e-07,
            -5.435648523744599e-09,
            2.1396386455155052e-10,
            -6.920345271987246e-12,
            1.8739842272474174e-13,
            -4.314284548888241e-15,
            8.552731121040337e-17,
            -1.4759119010154299e-18,
        ),
    )
    return x * near * g / (z + 4.0)


@kernel
def _miller_j01[F: fp](x: F) -> tuple[F, F]:
    """J0(x) and J1(x) for 8 below x at most 30 by Miller's backward recurrence from order 80: f_(k-1) = (2k/x) f_k -
    f_(k+1), normalized by J0 + 2 sum of J_(2j) = 1. The step divides once: multiplying by 1/x is less accurate in both
    float64 and float32. The stored values are scaled by 2**-100 whenever they pass 1e30, which keeps float32 in range;
    the scaling multiplies numerator and denominator alike."""
    one = x * 0.0 + 1.0
    f_above = x * 0.0
    f = x * 0.0 + 1e-30
    total = x * 0.0
    sign = x * 0.0 - 1.0
    for j in range(79):
        k = 80 - j
        below = (2 * k) / x * f - f_above
        total = total + (1.0 + sign) * below
        sign = sign * -1.0
        f_above = f
        f = below
        scale = math.where(math.abs(below) > 1e30, 7.888609052210118e-31, one)
        f = f * scale
        f_above = f_above * scale
        total = total * scale
    f1 = f
    f0 = 2.0 / x * f1 - f_above
    total = total + f0
    return f0 / total, f1 / total


@kernel
def _hankel_pq[F: fp](x: F, mu: F) -> tuple[F, F]:
    """The Hankel expansion's P and Q for order nu with mu = 4 nu**2 at x above 30: P = sum of (-1)**k s_(2k) and
    Q = sum of (-1)**k s_(2k+1), where s_m = a_m / x**m and s_m / s_(m-1) = (mu - (2m-1)**2) / (8 m x), 10 terms."""
    ep = x * 0.0 + 1.0
    op = (mu - 1.0) / (8.0 * x)
    p = ep
    q = op
    sign = x * 0.0 + 1.0
    for k in range(1, 11):
        sign = sign * -1.0
        ep = (
            ep
            * (mu - (4 * k - 3) * (4 * k - 3))
            / (8 * (2 * k - 1))
            / x
            * (mu - (4 * k - 1) * (4 * k - 1))
            / (8 * (2 * k))
            / x
        )
        op = (
            op
            * (mu - (4 * k - 1) * (4 * k - 1))
            / (8 * (2 * k))
            / x
            * (mu - (4 * k + 1) * (4 * k + 1))
            / (8 * (2 * k + 1))
            / x
        )
        p = p + sign * ep
        q = q + sign * op
    return p, q


@Unary
@operation
def j0[F: fp](x: F) -> F:
    """The Bessel function of the first kind of order 0, even and one at zero; NaN at infinity, as scipy gives, and
    accurate at large whole x, where the phase x - pi/4 is never rounded.

    Approximate, measured on apple_m4 over uniform float32 operands: absolute error 1.2e-7 on [0, 2], 9e-8 on (2, 8],
    1.6e-7 on (8, 30], 3.6e-8 on (30, 300], and 1.3e-9 to 1e-8 beyond 300 (the test bounds are 1e-6, 5e-6 and 5e-5
    there). Its zeros at 2.4048 and 5.5201 are factored out; the zero at 8.6537 is left to the recurrence.
    """
    ax = math.abs(x)
    series = _j0_series(math.where(ax <= 2.0, ax, 2.0))
    near = _j0_zeros(math.where(ax <= 8.0, ax, 8.0))
    miller, _ = _miller_j01(ax)
    p, q = _hankel_pq(ax, ax * 0.0)
    hankel = 0.5641895835477563 / math.sqrt(ax) * ((p + q) * math.cos(ax) + (p - q) * math.sin(ax))
    return math.where(
        ax == math.inf,
        math.nan,
        math.where(ax <= 2.0, series, math.where(ax <= 8.0, near, math.where(ax <= 30.0, miller, hankel))),
    )


@Unary
@operation
def j1[F: fp](x: F) -> F:
    """The Bessel function of the first kind of order 1, odd, zero at zero, NaN at infinity (scipy j1), and accurate at
    large whole x, where the phase x - 3 pi/4 is never rounded.

    Approximate, measured on apple_m4 over uniform float32 operands: absolute error 1.3e-7 on [0, 2], 1.6e-7 on (2, 4],
    9.7e-8 on (4, 8], 1.5e-7 on (8, 30], 3.0e-8 on (30, 300], and 1.4e-9 to 1e-8 beyond 300 (the test bounds are 1e-6,
    5e-6 and 5e-5 there). Its zeros at 3.8317 and 7.0156 are factored out exactly, so the integer operand 7 is 2.6 units
    of the last place on the i32 cell.
    """
    ax = math.abs(x)
    series = _j1_series(math.where(ax <= 3.0, ax, 3.0))
    near = _j1_zeros(math.where(ax <= 8.0, ax, 8.0))
    _, miller = _miller_j01(ax)
    p, q = _hankel_pq(ax, ax * 0.0 + 4.0)
    hankel = 0.5641895835477563 / math.sqrt(ax) * ((q - p) * math.cos(ax) + (p + q) * math.sin(ax))
    value = math.where(
        ax == math.inf,
        math.nan,
        math.where(ax <= 3.0, series, math.where(ax <= 8.0, near, math.where(ax <= 30.0, miller, hankel))),
    )
    return math.copysign(1.0, x) * value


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


@kernel
def _k0_small_ratio[F: fp](a: F) -> F:
    """P(a) / Q(a) of Boost's K0 on (0, 1] (Xiaogang Zhang and John Maddock, Boost Software License 1.0; coefficients
    from boost/math/special_functions/detail/bessel_k0.hpp, double precision), with a = x**2 / 4, ascending
    coefficients."""
    p = math.polyval(
        a,
        (
            -1.372509002685546267e-01,
            2.574916117833312855e-01,
            1.395474602146869316e-02,
            5.445476986653926759e-04,
            7.125159422136622118e-06,
        ),
    )
    q = math.polyval(
        a,
        (
            1.0,
            -5.458333438017788530e-02,
            1.291052816975251298e-03,
            -1.367653946978586591e-05,
        ),
    )
    return p / q


@kernel
def _k0_small_series[F: fp](s: F) -> F:
    """P(s) of Boost's K0 on (0, 1] (same source), with s = x**2: the series from which log(x) times a is subtracted."""
    p = math.polyval(
        s,
        (
            1.159315156584124484e-01,
            2.789828789146031732e-01,
            2.524892993216121934e-02,
            8.460350907213637784e-04,
            1.491471924309617534e-05,
            1.627106892422088488e-07,
            1.208266102392756055e-09,
            6.611686391749704310e-12,
        ),
    )
    return p


@kernel
def _k0_large_ratio[F: fp](w: F) -> F:
    """P(w) / Q(w) of Boost's K0 beyond 1 (same source), with w = 1 / x."""
    p = math.polyval(
        w,
        (
            2.533141373155002416e-01,
            3.628342133984595192e00,
            1.868441889406606057e01,
            4.306243981063412784e01,
            4.424116209627428189e01,
            1.562095339356220468e01,
            -1.810138978229410898e00,
            -1.414237994269995877e00,
            -9.369168119754924625e-02,
        ),
    )
    q = math.polyval(
        w,
        (
            1.0,
            1.494194694879908328e01,
            8.265296455388554217e01,
            2.162779506621866970e02,
            2.845145155184222157e02,
            1.851714491916334995e02,
            5.486540717439723515e01,
            6.118075837628957015e00,
            1.586261269326235053e-01,
        ),
    )
    return p / q


@Unary
@operation
def k0[F: fp](x: F) -> F:
    """The modified Bessel function of the second kind of order 0: infinite at zero, NaN below zero, and zero at
    infinity (scipy k0). Boost.Math's double-precision rational approximations (Xiaogang Zhang and John Maddock, Boost
    Software License 1.0; the coefficients are those of Boost's bessel_k0.hpp, ported as literals): on (0, 1] a series
    with log(x), beyond 1 exp(-x) / sqrt(x) times a rational in 1/x, split at 700 so that exp(-x) does not underflow
    early.

    Approximate, measured on apple_m4 over a dense grid of float32 values: 3 ulp.
    """
    quarter = x * x * 0.25
    a = (_k0_small_ratio(quarter) + 1.137250900268554688) * quarter + 1.0
    small = _k0_small_series(x * x) - math.log(x) * a
    ratio = _k0_large_ratio(1.0 / x) + 1.0
    large = math.where(
        x < 700.0,
        ratio * math.exp(-x) / math.sqrt(x),
        ratio * math.exp(-x * 0.5) / math.sqrt(x) * math.exp(-x * 0.5),
    )
    value = math.where(x <= 1.0, small, large)
    return math.where(x < 0.0, math.nan, math.where(x == 0.0, math.inf, value))


@kernel
def _k1_small_ratio[F: fp](a: F) -> F:
    """P(a) / Q(a) of Boost's K1 on (0, 1] (Xiaogang Zhang and John Maddock, Boost Software License 1.0; coefficients
    from boost/math/special_functions/detail/bessel_k1.hpp, double precision), with a = x**2 / 4, ascending
    coefficients."""
    p = a * 1.77231085381040811e-06 + 1.00302560256614306e-05
    p = p * a + 7.11842087490330300e-03
    p = p * a - 3.62137953440350228e-03
    q = a * -8.91196859397070326e-06 + 9.85972641934416525e-04
    q = q * a - 4.80414794429043831e-02
    q = q * a + 1.0
    return p / q


@kernel
def _k1_series_ratio[F: fp](s: F) -> F:
    """P(s) / Q(s) of Boost's K1 on (0, 1] (same source), with s = x**2: the rational that multiplies x in the
    series."""
    p = s * -2.49549522229072008e-05 - 2.70619343754051620e-03
    p = p * s - 7.80929703673074907e-02
    p = p * s - 3.07965757829206184e-01
    q = s * -1.49749618004162787e-06 + 2.64524577525962719e-04
    q = q * s - 2.36316836412163098e-02
    q = q * s + 1.0
    return p / q


@kernel
def _k1_large_ratio[F: fp](w: F) -> F:
    """P(w) / Q(w) of Boost's K1 beyond 1 (same source), with w = 1 / x."""
    p = math.polyval(
        w,
        (
            -1.97028041029226295e-01,
            -2.32408961548087617e00,
            -7.98269784507699938e00,
            -2.39968410774221632e00,
            3.28314043780858713e01,
            5.67713761158496058e01,
            3.30907788466509823e01,
            6.62582288933739787e00,
            3.08851840645286691e-01,
        ),
    )
    q = math.polyval(
        w,
        (
            1.0,
            1.41811409298826118e01,
            7.35979466317556420e01,
            1.77821793937080859e02,
            2.11014501598705982e02,
            1.19425262951064454e02,
            2.88448064302447607e01,
            2.27912927104139732e00,
            2.50358186953478678e-02,
        ),
    )
    return p / q


@Unary
@operation
def k1[F: fp](x: F) -> F:
    """The modified Bessel function of the second kind of order 1: infinite at zero, NaN below zero, and zero at
    infinity (scipy k1). Boost.Math's double-precision rational approximations (Xiaogang Zhang and John Maddock, Boost
    Software License 1.0; the coefficients are those of Boost's bessel_k1.hpp, ported as literals): on (0, 1] a series
    with log(x) and 1 / x, beyond 1 exp(-x) / sqrt(x) times a rational in 1/x, split at 700 as for k0.

    Approximate, measured on apple_m4 over a dense grid of float32 values: 3 ulp.
    """
    quarter = x * x * 0.25
    a = ((_k1_small_ratio(quarter) + 8.69547128677368164e-02) * quarter * quarter + quarter * 0.5 + 1.0) * x * 0.5
    small = _k1_series_ratio(x * x) * x + 1.0 / x + math.log(x) * a
    ratio = _k1_large_ratio(1.0 / x) + 1.45034217834472656
    large = math.where(
        x < 700.0,
        ratio * math.exp(-x) / math.sqrt(x),
        ratio * math.exp(-x * 0.5) / math.sqrt(x) * math.exp(-x * 0.5),
    )
    value = math.where(x <= 1.0, small, large)
    return math.where(x < 0.0, math.nan, math.where(x == 0.0, math.inf, value))


@kernel
def _k0_scaled[F: fp](x: F) -> F:
    """K0(x) times e**x: the series on (0, 1] times e**x, and beyond 1 the rational in 1 / x without its e**-x, so the
    value stays in range where K0 itself underflows in float32."""
    return math.where(x <= 1.0, k0(x) * math.exp(x), (_k0_large_ratio(1.0 / x) + 1.0) / math.sqrt(x))


@kernel
def _k1_scaled[F: fp](x: F) -> F:
    """K1(x) times e**x, as _k0_scaled, with the constant Boost's K1 adds to its rational."""
    return math.where(x <= 1.0, k1(x) * math.exp(x), (_k1_large_ratio(1.0 / x) + 1.45034217834472656) / math.sqrt(x))


@Binary
@operation
def kn[F: fp](n: F, x: F) -> F:
    """The modified Bessel function of the second kind of an integer order n, even in n, from 0 to 255: infinite at
    zero, zero at infinity, and NaN below zero. It is NaN for a non-integer order, where scipy keeps the integer part,
    and beyond order 255 (scipy kn). The ratio r(k) = K(k+1) / K(k) follows r(k) = 1 / r(k-1) + 2k / x from K1 / K0,
    which never leaves the range of float32, and the product of the ratios, kept as a mantissa with a power-of-two
    exponent, gives K(n) / K(0) without underflowing the seeds where K0 and K1 themselves underflow (x above about 86).

    Approximate, measured on apple_m4 over a dense grid of float32 values: 30 ulp (29 measured). Float64 matches mpmath
    to about 1e-15 wherever scipy's kn overflows to inf at a finite value (eight points on the test grid).
    """
    order = math.abs(n)
    # 1.0 in x's type; unlike x * 0.0 it is never NaN, so the exponent stays an integer for every x
    one = math.abs(math.copysign(1.0, x))
    scaled = _k0_scaled(x)
    ratio = _k1_scaled(x) / scaled
    mant = one
    expo = one - one
    value_mant = mant
    value_expo = expo
    for k in range(0, 255):
        mant = mant * ratio
        big = math.abs(mant) > 1.152921504606846976e18
        mant = math.where(big, mant * 8.673617379884035472e-19, mant)
        expo = math.where(big, expo + 60.0, expo)
        small = math.abs(mant) < 8.673617379884035472e-19
        mant = math.where(small, mant * 1.152921504606846976e18, mant)
        expo = math.where(small, expo - 60.0, expo)
        value_mant = math.where(order == k + 1, mant, value_mant)
        value_expo = math.where(order == k + 1, expo, value_expo)
        ratio = 1.0 / ratio + (2 * (k + 1)) / x
    safe = math.where(math.abs(x) < 1000.0, x, one)
    shift = math.floor(
        safe * 1.4426950408889634 + 0.5
    )  # e**-x = e**r * 2**-shift, with r = -x + shift ln 2 in [-0.35, 0.35]
    r = -safe + shift * 0.693359375 + shift * -2.1219444005469058e-4
    value = math.ldexp(scaled * value_mant * math.exp(r), (value_expo - shift).to(i32))
    value = math.where(x == 0.0, math.inf, value)
    value = math.where(math.abs(x) >= 1000.0, 0.0, value)
    return math.where((x < 0.0) or (x != x) or (order > 255.0) or (order != math.floor(order)), math.nan, value)


@Binary
@operation
def yn[F: fp](n: F, x: F) -> F:
    """The Bessel function of the second kind of an integer order n, from -255 to 255: Y(-n) = (-1)**n Y(n), -infinity
    at zero, NaN below zero, and NaN for a non-integer order, where scipy keeps the integer part, and beyond order 255
    (scipy yn). The forward recurrence Y(k+1) = (2k / x) Y(k) - Y(k-1) runs from Y0 and Y1, which is stable for Y since
    Y grows with its order. Once Y(k-1) has overflowed to -infinity it is dropped from the difference, since Y(k+1) is
    -infinity as well and the subtraction would give NaN. Beyond x = 300 the value comes from the Hankel expansion with
    forward recurrences in the order (the route of `jv`): the recurrence from Y0 and Y1 drifts to 5e-10 relative in
    float64 there, the same drift as scipy's yn, while the Hankel route is within 6e-11 of mpmath at the worst grid
    points (5.6e-13 at order 100, x = 2298).

    Approximate, measured on apple_m4 over a dense grid of float32 values: within the larger of 2e-6 absolute (where
    the value is below 1 in magnitude; 1.1e-6 measured on neon) and 52 ulp (51 measured on apple_m4 at order 150, the
    error growing with the order as the forward recurrence accumulates rounding).
    """
    order = math.abs(n)
    prev = y0(x)
    cur = y1(x)
    value = math.where(order == 0.0, prev, cur)
    for k in range(1, 256):
        nxt = (2 * k) / x * cur - math.where(math.abs(prev) == math.inf, 0.0, prev)
        value = math.where(order == k + 1, nxt, value)
        prev = cur
        cur = nxt
    _, large = _jy_large_nonneg(order, math.abs(x))
    value = math.where(x > 300.0, large, value)
    value = math.where(x == 0.0, -math.inf, value)
    odd = order - 2.0 * math.floor(order * 0.5) == 1.0
    value = math.where(n < 0.0, math.where(odd, -value, value), value)
    return math.where((x < 0.0) or (order > 255.0) or (order != math.floor(order)), math.nan, value)


@kernel
def _j_series_order[F: fp](x: F, order: F) -> F:
    """J(order) of x for 0 at most x at most 4 and an integer order: (x / 2)**order / order! times the series in
    -(x / 2)**2
    with the term ratio -(x**2 / 4) / (j (j + order)), 30 terms."""
    one = x * 0.0 + 1.0
    half = x * 0.5
    lead = one
    for k in range(1, 256):
        lead = math.where(order >= k, lead * half / k, lead)
    quarter = -(x * x * 0.25)
    term = lead
    total = lead
    for j in range(1, 31):
        term = term * quarter / (j * (j + order))
        total = total + term
    return total


@kernel
def _miller_j_order[F: fp](x: F, order: F) -> F:
    """J(order) of x for 4 below x at most 300 by Miller's backward recurrence from order 400, f(k-1) = (2k / x) f(k) -
    f(k+1), normalized by J0 + 2 sum of J(2j) = 1. The stored values are scaled by 2**-100 whenever they pass 1e30,
    which keeps float32 in range; the scaling multiplies numerator and denominator alike."""
    one = x * 0.0 + 1.0
    f_above = x * 0.0
    f = x * 0.0 + 1e-30
    total = x * 0.0
    value = x * 0.0
    sign = x * 0.0 - 1.0
    for j in range(399):
        k = 400 - j
        below = (2 * k) / x * f - f_above
        total = total + (1.0 + sign) * below
        value = math.where(order == k - 1, below, value)
        sign = sign * -1.0
        f_above = f
        f = below
        scale = math.where(math.abs(below) > 1e30, 7.888609052210118e-31, one)
        f = f * scale
        f_above = f_above * scale
        total = total * scale
        value = value * scale
    f0 = 2.0 / x * f - f_above
    total = total + f0
    value = math.where(order == 0.0, f0, value)
    return value / total


@kernel
def _cycles[F: fp](x: F) -> F:
    """The fraction f of a cycle of x: x / (2 pi) = k + f with k the nearest integer, to about 1e-10 cycles. The
    reciprocal 1 / (2 pi) is split into two float32 constants and x times it is a float pair (q_hi, q_err), so the
    integer part is removed before the fraction is formed and no large value is rounded in the fraction."""
    ch = 0.15915493667125702
    cl = 6.420638316725915e-09
    q_hi = x * ch
    q_err = math.fma(x, ch, -q_hi) + x * cl
    k = math.floor(q_hi + 0.5)
    return (q_hi - k) + q_err


@kernel
def _hankel_pair[F: fp](x: F, m: F) -> tuple[F, F]:
    """J(m, x) and Y(m, x) for |m| at most 3/2 and x above 300, from the Hankel expansion H(m, x) = sqrt(2 / (pi x))
    exp(i omega) sum_k i**k a_k(m) / x**k, with omega = x - m pi / 2 - pi / 4 reduced through `_cycles` (so the
    phase carries only the rounding of the reduced angle) and a_k(m) = prod_j (4 m**2 - (2 j - 1)**2) / (k! 8**k), 20
    terms (the terms fall as k / (2 x) from the first)."""
    f = _cycles(x)
    phi = f * 6.2831854820251465 + f * -1.748455600074497e-07 - (m * 1.5707963267948966 + 0.7853981633974483)
    cs = math.cos(phi)
    sn = math.sin(phi)
    one = math.abs(math.copysign(1.0, x))
    ur = one
    ui = one * 0.0
    t = one
    a_re = one
    a_im = one * 0.0
    m2 = 4.0 * m * m
    for k in range(1, 21):
        t = t * (m2 - (2 * k - 1) * (2 * k - 1)) / (8 * k * x)
        ur, ui = -ui, ur
        a_re = a_re + ur * t
        a_im = a_im + ui * t
    w = math.sqrt(2.0 / (math.pi * x))
    return w * (a_re * cs - a_im * sn), w * (a_re * sn + a_im * cs)


@kernel
def _jy_large_nonneg[F: fp](nu: F, x: F) -> tuple[F, F]:
    """J(nu, x) and Y(nu, x) for nu at least 0 (at most 255.5) and x above 300. The order is split as nu = mu + nl; the
    Hankel expansion gives the pairs at mu and mu + 1 (`_hankel_pair`), and the forward recurrences for J and for Y
    carry them to nu over the masked 256 possible steps. The recurrence for Y is stable at any order; the one for J is
    stable because nu < x throughout this domain. An overflowing Y stays infinite, as in the small-x route."""
    nl = math.floor(nu + 0.5)
    mu = nu - nl
    ja, ya = _hankel_pair(x, mu)
    jb, yb = _hankel_pair(x, mu + 1.0)
    two_over_x = 2.0 / x
    for k in range(1, 256):
        c = (mu + k) * two_over_x
        j_next = c * jb - ja
        y_next = math.where(math.abs(yb) == math.inf, c * yb, c * yb - ya)
        active = nl >= (k + 1)
        ja = math.where(active, jb, ja)
        jb = math.where(active, j_next, jb)
        ya = math.where(active, yb, ya)
        yb = math.where(active, y_next, yb)
    return math.where(nl >= 1.0, jb, ja), math.where(nl >= 1.0, yb, ya)


@Binary
@operation
def jn[F: fp](n: F, x: F) -> F:
    """The Bessel function of the first kind of an integer order n, from -255 to 255: J(-n) = (-1)**n J(n), J(-x) =
    (-1)**n J(x), zero at zero for n nonzero, NaN at infinity, and NaN for a non-integer order (scipy jn gives the real
    order there, which krn does not compute). Orders 0 and 1 are j0 and j1. The power series serves 0 at most |x| at
    most 4, Miller's backward recurrence serves up to 300, and beyond 300 the Hankel expansion with forward recurrences
    in the order serves every order up to 255 (`_jy_large_nonneg`, the route of `jv`).

    Approximate, measured on apple_m4 over the test grid of float32 values: absolute error 1.3e-7 on [0, 4], 1.0e-7 on
    (4, 30], and 2.3e-7 on (30, 300] for every order; beyond 300 the error is 3.6e-6 of the amplitude sqrt(2 / (pi x)),
    about 2e-7 absolute at x = 300 (neon, float64, agrees to 4e-15 of the amplitude against mpmath).
    """
    order = math.abs(n)
    ax = math.abs(x)
    large_j, _ = _jy_large_nonneg(order, ax)
    value = math.where(
        ax <= 4.0,
        _j_series_order(ax, order),
        math.where(ax <= 300.0, _miller_j_order(ax, order), math.where(order <= 255.5, large_j, math.nan)),
    )
    j0_value = j0(ax)
    j1_value = j1(ax)
    value = math.where(order == 0.0, j0_value, math.where(order == 1.0, j1_value, value))
    odd = order - 2.0 * math.floor(order * 0.5) == 1.0
    value = math.where(n < 0.0, math.where(odd, -value, value), value)
    value = math.where(x < 0.0, math.where(odd, -value, value), value)
    return math.where((order > 255.0) or (order != math.floor(order)), math.nan, value)


@kernel
def _temme_gammas[F: fp](mu: F) -> tuple[F, F, F, F]:
    """gam1, gam2, 1 / Gamma(1 + mu) and 1 / Gamma(1 - mu) for |mu| at most 1/2, as Temme defines them: gam1 =
    (1 / Gamma(1 - mu) - 1 / Gamma(1 + mu)) / (2 mu) and gam2 = (1 / Gamma(1 - mu) + 1 / Gamma(1 + mu)) / 2. They are
    series in mu from the Taylor coefficients g(k) of 1 / Gamma(1 + z), so gam1 has no 0 / 0 at mu = 0. The coefficients
    are Abramowitz and Stegun 6.1.34 (c(k + 1)), derived with mpmath and checked against the table's first digits; 21
    terms bound the error below float64 rounding for |mu| at most 1/2."""
    m2 = mu * mu
    gam2 = math.polyval(
        m2,
        (
            1.0,
            -0.65587807152025388108,
            0.1665386113822914895,
            -0.0096219715278769735621,
            -0.0011651675918590651121,
            0.00012805028238811618615,
            -1.2504934821426706573e-6,
            -2.0563384169776071035e-7,
            5.0020076444692229301e-9,
            1.0434267116911005105e-10,
            -3.6968056186422057082e-12,
        ),
    )
    gam1 = math.polyval(
        m2,
        (
            -0.57721566490153286061,
            0.042002635034095235529,
            0.042197734555544336748,
            -0.0072189432466630995424,
            0.00021524167411495097282,
            0.000020134854780788238656,
            -1.1330272319816958824e-6,
            -6.1160951044814158179e-9,
            1.1812745704870201446e-9,
            -7.782263439905071254e-12,
        ),
    )
    gampl = math.polyval(
        mu,
        (
            1.0,
            0.57721566490153286061,
            -0.65587807152025388108,
            -0.042002635034095235529,
            0.1665386113822914895,
            -0.042197734555544336748,
            -0.0096219715278769735621,
            0.0072189432466630995424,
            -0.0011651675918590651121,
            -0.00021524167411495097282,
            0.00012805028238811618615,
            -0.000020134854780788238656,
            -1.2504934821426706573e-6,
            1.1330272319816958824e-6,
            -2.0563384169776071035e-7,
            6.1160951044814158179e-9,
            5.0020076444692229301e-9,
            -1.1812745704870201446e-9,
            1.0434267116911005105e-10,
            7.782263439905071254e-12,
            -3.6968056186422057082e-12,
        ),
    )
    gammi = math.polyval(
        mu,
        (
            1.0,
            -0.57721566490153286061,
            -0.65587807152025388108,
            0.042002635034095235529,
            0.1665386113822914895,
            0.042197734555544336748,
            -0.0096219715278769735621,
            -0.0072189432466630995424,
            -0.0011651675918590651121,
            0.00021524167411495097282,
            0.00012805028238811618615,
            0.000020134854780788238656,
            -1.2504934821426706573e-6,
            -1.1330272319816958824e-6,
            -2.0563384169776071035e-7,
            -6.1160951044814158179e-9,
            5.0020076444692229301e-9,
            1.1812745704870201446e-9,
            1.0434267116911005105e-10,
            -7.782263439905071254e-12,
            -3.6968056186422057082e-12,
        ),
    )
    return gam1, gam2, gampl, gammi


@kernel
def _temme_pair[F: fp](x: F, mu: F) -> tuple[F, F]:
    """K(mu) and K(mu + 1), each times e**x, for 0 < x < 2 and |mu| at most 1/2, by Temme's series (Temme 1975; the
    layout of Numerical Recipes' bessik, written from the series). The argument mu log(x / 2) is split into an
    error-free
    pair with fma, and its exponential is e**hi (1 + lo), so the one rounding left is that of the logarithm itself. The
    sums run 25 terms, enough for x below 2 in float64."""
    gam1, gam2, gampl, gammi = _temme_gammas(mu)
    one = x * 0.0 + 1.0
    pimu = math.pi * mu
    fact = math.where(mu == 0.0, one, pimu / math.sin(pimu))
    d = -math.log(x * 0.5)
    e = mu * d
    e_lo = math.fma(mu, d, -e)
    fact2 = math.where(e == 0.0, one, math.sinh(e) / e)
    ff = fact * (gam1 * math.cosh(e) + gam2 * fact2 * d)
    ee = math.exp(e) * (one + e_lo)
    p = 0.5 * ee / gampl
    q = 0.5 / (ee * gammi)
    quarter = x * x * 0.25
    total = ff
    sum1 = p
    c = one
    for i in range(1, 26):
        ff = (i * ff + p + q) / (i * i - mu * mu)
        c = c * quarter / i
        p = p / (i - mu)
        q = q / (i + mu)
        total = total + c * ff
        sum1 = sum1 + c * (p - i * ff)
    scale = math.exp(x)
    return total * scale, sum1 * (2.0 / x) * scale


@kernel
def _steed_pair[F: fp](x: F, mu: F) -> tuple[F, F]:
    """K(mu) and K(mu + 1), each times e**x, for x at least 2 and |mu| at most 1/2, from Steed's continued fraction CF2
    (the method of Temme and Steed, in the layout of Numerical Recipes' bessik, written from the method). The fraction
    runs at most 80 terms. The coefficient c grows like i!, so c and the chain of q values that multiplies it are kept
    under a common implicit scale, renormalized by 2**30 whenever c leaves [2**-30, 2**30]; the products c q(i) are
    unchanged by that scale. Once the increment delh has underflowed to exactly zero, s and h cannot change again, so
    the state is frozen there: the q chain keeps growing otherwise and overflows float32 (about term 70). The freeze is
    exact, and 80 terms reach the float64 rounding floor for x from 2 up (about 70 terms at x = 2)."""
    one = x * 0.0 + 1.0
    a1 = 0.25 - mu * mu
    b = (1.0 + x) * 2.0
    d = one / b
    h = d
    delh = d
    q1 = x * 0.0
    q2 = one
    q = a1
    c = a1
    a = -a1
    s = one + q * delh
    for i in range(2, 82):
        a = a - 2 * (i - 1)
        c = -a * c / i
        qnew = (q1 - b * q2) / a
        q1 = q2
        q2 = qnew
        q = q + c * qnew
        b = b + 2.0
        d = one / (b + a * d)
        delh = (b * d - one) * delh
        h = h + delh
        s = s + math.where(delh != 0.0, q * delh, one - one)
        big = math.abs(c) > 1073741824.0
        small = (math.abs(c) < 9.313225746154785e-10) & (c != 0.0)
        c = math.where(big, c * 9.313225746154785e-10, math.where(small, c * 1073741824.0, c))
        q1 = math.where(big, q1 * 1073741824.0, math.where(small, q1 * 9.313225746154785e-10, q1))
        q2 = math.where(big, q2 * 1073741824.0, math.where(small, q2 * 9.313225746154785e-10, q2))
    h = a1 * h
    root = math.sqrt(math.pi * 0.5 / x)
    k_mu = root / s
    return k_mu, k_mu * (mu + x + 0.5 - h) / x


@kernel
def _asymptotic_pair[F: fp](x: F, mu: F) -> tuple[F, F]:
    """K(mu) and K(mu + 1), each times e**x, for x above 100 and |mu| at most 1/2, from the asymptotic series of K:
    sqrt(pi / (2 x)) times the sum of terms whose ratio is (4 nu**2 - (2k - 1)**2) / (8 k x), 12 terms."""
    one = x * 0.0 + 1.0
    m4 = mu * mu * 4.0
    m41 = (mu + 1.0) * (mu + 1.0) * 4.0
    t0 = one
    t1 = one
    s0 = one
    s1 = one
    for k in range(1, 13):
        t0 = t0 * (m4 - (2 * k - 1) * (2 * k - 1)) / (8 * k) / x
        t1 = t1 * (m41 - (2 * k - 1) * (2 * k - 1)) / (8 * k) / x
        s0 = s0 + t0
        s1 = s1 + t1
    root = math.sqrt(math.pi * 0.5 / x)
    return root * s0, root * s1


@kernel
def _scaled_k_pair[F: fp](x: F, v: F) -> tuple[F, F, F, F]:
    """The scaled K values S = K e**x at the orders nu = |v| and nu + 1, each as a mantissa and a power-of-two exponent,
    (m0, e0) and (m1, e1) with S = m 2**e. The seeds at mu = |v| - nl (|mu| at most 1/2, nl the integer nearest |v|)
    are Temme's series, Steed's continued fraction or the asymptotic series by the range of x, and the forward
    recurrence K(k+1) = K(k-1) + (2k / x) K(k) runs up to order nu + 1, renormalized by 2**60 as it grows. The seeds
    are scaled by e**x, so nothing underflows; the recurrence is stable for K."""
    order = math.abs(v)
    nl = math.floor(order + 0.5)
    mu = order - nl
    t0, t1 = _temme_pair(x, mu)
    c0, c1 = _steed_pair(x, mu)
    a0, a1 = _asymptotic_pair(x, mu)
    prev = math.where(x < 2.0, t0, math.where(x <= 100.0, c0, a0))
    cur = math.where(x < 2.0, t1, math.where(x <= 100.0, c1, a1))
    one = math.abs(math.copysign(1.0, x))
    s_max = math.where(math.abs(prev) > math.abs(cur), math.abs(prev), math.abs(cur))
    lg0 = math.floor(math.log2(math.where(s_max > 0.0, s_max, one)))
    lg0 = math.where(lg0 > 120.0, 120.0 * one, math.where(lg0 < -120.0, -120.0 * one, lg0))
    seed_scale = math.ldexp(one, (-lg0).to(i32))
    prev = prev * seed_scale
    cur = cur * seed_scale
    expo = lg0
    m0 = math.where(nl == 0.0, prev, cur)
    m1 = cur
    e0 = expo
    e1 = expo
    for k in range(1, 257):
        nxt = prev + (mu + k) * 2.0 / x * cur
        big = math.abs(nxt) > 1024.0
        lg = math.floor(math.log2(math.where(big, math.abs(nxt), one)))
        lg = math.where(lg > 120.0, 120.0 * one, math.where(lg < -120.0, -120.0 * one, lg))
        scale = math.ldexp(one, (-lg).to(i32))
        nxt = nxt * scale
        cur = cur * scale
        expo = expo + lg
        m0 = math.where(nl == k + 1, nxt, m0)
        e0 = math.where(nl == k + 1, expo, e0)
        m1 = math.where(nl == k, nxt, m1)
        e1 = math.where(nl == k, expo, e1)
        prev = cur
        cur = nxt
    return m0, e0, m1, e1


@kernel
def _debye_pair[F: fp](x: F, nu: F) -> tuple[F, F]:
    """I(nu, x) and K(nu, x) for large nu by Debye's uniform expansion at z = x / nu, with the first two correction
    terms of U(p) at p = 1 / sqrt(1 + z**2). Each is an exponential of nu eta(z), so a value past the float range comes
    out as exactly 0 or infinity from the type's own exp, with no range test."""
    z = x / nu
    root = math.sqrt(1.0 + z * z)
    t = 1.0 / root
    eta = root + math.log(z / (1.0 + root))
    u1 = (3.0 * t - 5.0 * t * t * t) / 24.0 / nu
    u2 = (81.0 * t * t - 462.0 * t * t * t * t + 385.0 * t * t * t * t * t * t) / 1152.0 / (nu * nu)
    i_value = math.exp(nu * eta) * (1.0 + u1 + u2) / math.sqrt(2.0 * math.pi * nu * root)
    k_value = math.sqrt(math.pi / (2.0 * nu)) * math.exp(-nu * eta) * (1.0 - u1 + u2) / math.sqrt(root)
    return i_value, k_value


@Binary
@operation
def kv[F: fp](v: F, x: F) -> F:
    """The modified Bessel function of the second kind of real order v, even in v: infinite at zero, zero at infinity,
    and NaN below zero (scipy kv). Up to |v| = 255.5 the seeds K(mu) and K(mu + 1) at mu = |v| - nl, where nl is the
    nearest integer to |v|, come from Temme's series below 2, Steed's continued fraction up to 100 and
    the asymptotic series beyond. They are scaled by e**x, so the forward recurrence K(k+1) = K(k-1) + (2k / x) K(k),
    which is stable for K, runs without underflow; the mantissa carries a power-of-two exponent, and e**-x is applied
    once at the end, split as in kn.

    Approximate, measured on apple_m4 over a dense grid of float32 values: 11 ulp for x below 2 (Temme's series; the
    worst is order 1/2 at x = 2.4e-6, where the logarithm's rounding enters through mu log(x / 2)), 47 ulp for x from
    2 to 100 (Steed's continued fraction, worst at order 150, where the forward recurrence accumulates the rounding of
    its steps), and
    12 ulp above 100 (the asymptotic series). neon gives 14, 46 and 13 ulp. Float64 on neon agrees with scipy to 1.4e-13
    relative. Above |v| = 255.5 the value is Debye's expansion (`_debye_pair`), which is exactly 0 or infinity where the
    value leaves the float range; orders from 256 to 2048 agree with scipy to 1e-9 relative in float64 on neon.
    """
    order = math.abs(v)
    one = math.abs(math.copysign(1.0, x))
    m0, e0, _, _ = _scaled_k_pair(x, v)
    safe = math.where(math.abs(x) < 1000.0, x, one)
    shift = math.floor(safe * 1.4426950408889634 + 0.5)
    r = -safe + shift * 0.693359375 + shift * -2.1219444005469058e-4
    value = math.ldexp(m0 * math.exp(r), (e0 - shift).to(i32))
    value = math.where(x == 0.0, math.inf, value)
    value = math.where(math.abs(x) >= 1000.0, 0.0, value)
    _, big_k = _debye_pair(x, order)
    value = math.where(order > 255.5, big_k, value)
    return math.where((x < 0.0) or (x != x), math.nan, value)


@Binary
@operation
def iv[F: fp](v: F, x: F) -> F:
    """The modified Bessel function of the first kind of real order v, even-or-odd in x as scipy gives it: for integer
    order I(-x) = (-1)**v I(x) and NaN for a non-integer order at negative x, zero at zero for v above zero, infinite at
    zero for a negative non-integer v, 1 at zero for v zero, NaN at infinity, and I(-v) = I(v) + (2 / pi) sin(v pi) K(v)
    for negative v (scipy iv). Computed as in kv, with the Wronskian I(nu) K(nu + 1) + I(nu + 1) K(nu) = 1 / x: the
    ratio I(nu + 1) / I(nu) comes from its continued fraction, evaluated backward for 300 terms, and I(nu) follows from
    the scaled K values of kv. For |v| at most 255.5 the value overflows to infinity past the float range (from about
    709 in float64 and 89 in float32), and it is infinite from |x| = 1000 on. Above 255.5 it is Debye's expansion
    (`_debye_pair`), which is exactly 0 or infinity where the value leaves the float range.

    Approximate, measured on apple_m4 over a dense grid of float32 values: 22 ulp for |x| below 2 (the worst at order
    -1/2, x = 1e-20; neon 11 ulp), 37 ulp for 2 to 100 (worst at order 150), 19 ulp for 100 to 300, and 6 ulp at
    negative x (neon 5). Float64 on neon agrees with scipy to 1.9e-13 relative below 300, and to 1.5e-15 for x from 301
    to 1500 (checked against mpmath as well; the order-255.5 case needed the forward loop of `_scaled_k_pair` to run
    through order 256). Orders from 256 to 2048 agree with scipy to 1e-9 relative in float64 on neon, for x from 0 to
    3000.
    """
    order = math.abs(v)
    ax = math.abs(x)
    one = math.abs(math.copysign(1.0, x))
    m0, e0, m1, e1 = _scaled_k_pair(ax, v)
    ratio = ax * 0.0
    for j in range(1, 301):
        ratio = 1.0 / (2.0 * (order + (301 - j)) / ax + ratio)
    top = math.where(e0 > e1, e0, e1)
    dm = math.ldexp(m1, (e1 - top).to(i32)) + ratio * math.ldexp(m0, (e0 - top).to(i32))
    safe = math.where(ax < 1000.0, ax, one)
    shift = math.floor(safe * 1.4426950408889634 + 0.5)
    rp = safe - shift * 0.693359375 + shift * 2.1219444005469058e-4
    pos = math.ldexp(math.exp(rp) / (ax * dm), (shift - top).to(i32))
    nl = math.floor(order + 0.5)
    mu = order - nl
    parity = nl - 2.0 * math.floor(nl * 0.5)
    sign = one - 2.0 * parity
    term = math.ldexp((2.0 / math.pi) * sign * math.sin(math.pi * mu) * m0 * math.exp(-rp), (e0 - shift).to(i32))
    value = math.where(v < 0.0, pos + term, pos)
    value = math.where(ax >= 1000.0, math.inf, value)
    big_i, big_k = _debye_pair(ax, order)
    big_term = math.where(mu == 0.0, 0.0, (2.0 / math.pi) * sign * math.sin(math.pi * mu) * big_k)
    value = math.where(order > 255.5, math.where(v < 0.0, big_i + big_term, big_i), value)
    nonint = order != math.floor(order)
    at_zero = math.where(order == 0.0, one, math.where(v < 0.0, math.where(nonint, math.inf, 0.0), 0.0))
    value = math.where(ax == 0.0, at_zero, value)
    value = math.where(x < 0.0, math.where(nonint, math.nan, sign * value), value)
    return math.where(x != x, math.nan, value)
