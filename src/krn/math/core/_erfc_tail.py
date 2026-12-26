from ._base import fp, kernel
from .exp import exp
from .poly import poly
from .recip import recip

FAR = 2.857142857142857
EXP_MINUS_9_16THS = 0.569782824730923


@kernel
def _erfc_ratio[F: fp](t: F) -> tuple[F, F]:
    """The numerator and the denominator of fdlibm's R / S in 1 / t**2.

    One pair of polynomials serves t below 1 / 0.35 and another serves t past it."""
    s = 1.0 / (t * t)
    numerator = poly(
        s,
        (
            -9.86494403484714822705e-03,
            -6.93858572707181764372e-01,
            -1.05586262253232909814e01,
            -6.23753324503260060396e01,
            -1.62396669462573470355e02,
            -1.84605092906711035994e02,
            -8.12874355063065934246e01,
            -9.81432934416914548592e00,
        ),
    )
    denominator = poly(
        s,
        (
            1.0,
            1.96512716674392571292e01,
            1.37657754143519042600e02,
            4.34565877475229228821e02,
            6.45387271733267880336e02,
            4.29008140027567833386e02,
            1.08635005541779435134e02,
            6.57024977031928170135e00,
            -6.04244152148580987438e-02,
        ),
    )
    numerator_far = poly(
        s,
        (
            -9.86494292470009928597e-03,
            -7.99283237680523006574e-01,
            -1.77579549177547519889e01,
            -1.60636384855821916062e02,
            -6.37566443368389627722e02,
            -1.02509074650356538176e03,
            -4.83519191608651397019e02,
        ),
    )
    denominator_far = poly(
        s,
        (
            1.0,
            3.03380607434824582924e01,
            3.25792512996573918826e02,
            1.53672958608443695994e03,
            3.19985821950859553908e03,
            2.55305040643316442583e03,
            4.74528541206955367215e02,
            -2.24409524465858183362e01,
        ),
    )
    near = t < FAR
    return numerator if near else numerator_far, denominator if near else denominator_far


@kernel
def _erfc_tail[F: fp](ax: F) -> F:
    """fdlibm's erfc on [1.25, inf): exp(-z * z - 9/16) * exp((z - ax) * (z + ax) + R / S) / ax, with z the 12-bit high
    part of ax, so that z * z is exact. The exponent is split so that its rounding stays small."""
    t = ax if ax < 28.0 else recip(ax) * 0.0 + 28.0
    numerator, denominator = _erfc_ratio(t)
    c = t * 4097.0
    z = c - (c - t)
    return exp(z * z * -1.0) * EXP_MINUS_9_16THS * exp((z - t) * (z + t) + numerator / denominator) / t
