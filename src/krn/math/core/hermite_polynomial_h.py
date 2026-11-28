from ._base import fp, i32, operation
from ._hermite_h import _hermite_h


@operation
def hermite_polynomial_h[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.hermite_polynomial_h: the physicists' H_n(x), with torch's argument order."""
    return _hermite_h(n, x)
