from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._hermite_h import _hermite_h


@operation
def hermite[F: fp](n: i32 | int, x: F) -> F:
    """The physicists' Hermite polynomial H_n(x); scipy's eval_hermite(n, x)."""
    return _hermite_h(n, x)
