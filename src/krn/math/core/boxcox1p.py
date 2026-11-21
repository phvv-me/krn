from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._box_transform import _box_transform


@Binary
@operation
def boxcox1p[F: fp](x: F, lmbda: F) -> F:
    """The Box-Cox transform of 1 + x, ((1 + x)**lmbda - 1) / lmbda, and log1p(x) where lmbda is below 1e-19 in
    magnitude, as scipy takes it; NaN below x = -1 (scipy boxcox1p).

    Approximate, measured on apple_m4 over a dense grid of float32 pairs: 223 ulp, the worst at large
    |lmbda * log1p(x)|; the float32 product and log carry that error, so the bound grows with the product.
    """
    return math.where(math.abs(lmbda) < 1e-19, math.log1p(x), _box_transform(math.log1p(x), lmbda))
