from ._base import fp, i32, operation
from ._hermite_he import _hermite_he


@operation
def hermite_polynomial_he[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.hermite_polynomial_he: the probabilists' He_n(x), with torch's argument order."""
    return _hermite_he(n, x)
