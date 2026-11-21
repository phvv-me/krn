from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._hermite_he import _hermite_he


@operation
def hermite_polynomial_he[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.hermite_polynomial_he: the probabilists' He_n(x), with torch's argument order."""
    return _hermite_he(n, x)
