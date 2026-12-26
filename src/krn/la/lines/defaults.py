from ... import Tile, kernel, math
from ... import types as T


@kernel
def origin[A: T.fp](x: Tile[A], axis=-1, keepdims=False) -> A:
    """No center: each value stays where it is, a zero of the row's own type."""
    return x.dtype(0)


@kernel
def unit[A: T.fp](x: Tile[A], axis=-1, keepdims=False) -> A:
    """No scale: each moved value is kept as it is, a one of the row's own type."""
    return x.dtype(1)


@kernel
def norm[A: T.fp](x: Tile[A], axis=-1, *, keepdims=False, ord=2) -> Tile[A] | A:
    """The vector norm of a float tile over `axis`, as NumPy's `linalg.vector_norm`: `ord` 1 sums the magnitudes, 2 is
    the Euclidean norm and `math.inf` the largest magnitude."""
    if ord == 1:
        spread = math.abs(x).sum(axis=axis, keepdims=keepdims)
    elif ord == 2:
        spread = math.sqrt((x * x).sum(axis=axis, keepdims=keepdims))
    else:
        spread = math.abs(x).max(axis=axis, keepdims=keepdims)
    return spread
