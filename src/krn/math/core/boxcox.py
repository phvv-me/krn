from ._base import Binary, fp, math, operation
from ._box_transform import _box_transform


@Binary
@operation
def boxcox[F: fp](x: F, lmbda: F) -> F:
    """The Box-Cox transform, (x**lmbda - 1) / lmbda, and log(x) where lmbda is below 1e-19 in magnitude, as scipy takes
    it; NaN for a negative x (scipy boxcox)."""
    return math.log(x) if math.abs(lmbda) < 1e-19 else _box_transform(math.log(x), lmbda)
