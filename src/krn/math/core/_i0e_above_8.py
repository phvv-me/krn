from ... import math
from ...frontend.kernel import kernel
from ...types.numbers.floating import fp
from ._i_scaled_asymptotic import _i_scaled_asymptotic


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
