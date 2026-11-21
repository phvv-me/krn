from ... import math
from ...frontend.kernel import kernel
from ...types.numbers.floating import fp
from ._i_scaled_asymptotic import _i_scaled_asymptotic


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
