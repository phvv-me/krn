from ... import Tile, kernel
from ... import types as T


@kernel
def origin[A: T.fp](x: Tile[A], axis=-1, keepdims=False) -> A:
    """No center: each value stays where it is, a zero of the row's own type."""
    return x.dtype(0)


@kernel
def unit[A: T.fp](x: Tile[A], axis=-1, keepdims=False) -> A:
    """No scale: each moved value is kept as it is, a one of the row's own type."""
    return x.dtype(1)
