from ._base import Binary, fp, math, operation
from ._box_transform import _box_transform


@Binary
@operation
def boxcox1p[F: fp](x: F, lmbda: F) -> F:
    """The Box-Cox transform of 1 + x, ((1 + x)**lmbda - 1) / lmbda, and log1p(x) where lmbda is below 1e-19 in
    magnitude, as scipy takes it; NaN below x = -1 (scipy boxcox1p)."""
    return math.log1p(x) if math.abs(lmbda) < 1e-19 else _box_transform(math.log1p(x), lmbda)
