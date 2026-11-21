from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._laguerre import _laguerre


@operation
def laguerre_polynomial_l[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.laguerre_polynomial_l: L_n(x), with torch's argument order."""
    return _laguerre(n, x)
