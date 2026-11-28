from ... import math
from ...frontend.kernel import kernel
from ...types.numbers.floating import f32

# x erfcx(x) as a Chebyshev series in u = 1/x over [LOW, HIGH] = [1/10, 1/0.921875], least squares against scipy's
# float64 values, lowest term first
LOW = 0.1
MID = 0.5923728813559322
SPREAD = 2.030981067125646
SCALED_TERMS = (
    0.49219197034835815,
    -0.07618086040019989,
    -0.003530084155499935,
    0.002813539234921336,
    -0.0005915741203352809,
    4.999374505132437e-05,
    1.3140614100848325e-05,
    -7.1763752202969044e-06,
    1.81485518169211e-06,
    -2.3570930807181867e-07,
    -2.789407638204011e-08,
)


@kernel
def _erfc_far(z: f32, e: f32, u: f32) -> f32:
    """erfc of an f32 at least 0.921875 from its exact square z + e and its inverse u.

    It is exp(-z) (1 - e) S(u) u; zero for u below LOW, past 10, where erfc underflows in f32; a NaN stays NaN."""
    tail = math.exp(-z, method="precise") * (1.0 - e) * math.chebval((u - MID) * SPREAD, SCALED_TERMS) * u
    return math.where(u < LOW, 0.0, tail)
