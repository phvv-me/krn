from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._laguerre import _laguerre


@operation
def laguerre[F: fp](n: i32 | int, x: F) -> F:
    """The Laguerre polynomial L_n(x); scipy's eval_laguerre(n, x)."""
    return _laguerre(n, x)
