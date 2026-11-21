from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._hermite_h import _hermite_h


@operation
def hermite_polynomial_h[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.hermite_polynomial_h: the physicists' H_n(x), with torch's argument order."""
    return _hermite_h(n, x)
