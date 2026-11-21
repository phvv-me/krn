from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._box_transform import _box_transform


@Binary
@operation
def boxcox[F: fp](x: F, lmbda: F) -> F:
    """The Box-Cox transform, (x**lmbda - 1) / lmbda, and log(x) where lmbda is below 1e-19 in magnitude, as scipy
    takes it; NaN for a negative x (scipy boxcox).

    Approximate, measured on apple_m4 over a dense grid of float32 pairs: 198 ulp, the worst at large |lmbda * log(x)|;
    the float32 product and log carry that error, so the bound grows with the product.
    """
    return math.where(math.abs(lmbda) < 1e-19, math.log(x), _box_transform(math.log(x), lmbda))
