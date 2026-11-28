from ._base import fp, i32, operation
from ._hermite_h import _hermite_h


@operation
def hermite[F: fp](n: i32 | int, x: F) -> F:
    """The physicists' Hermite polynomial H_n(x); scipy's eval_hermite(n, x)."""
    return _hermite_h(n, x)
