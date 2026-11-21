from ..._internals.operation import operation
from ...types.numbers.floating import fp
from .norm3d import norm3d


@operation
def rnorm3d[F: fp](a: F, b: F, c: F) -> F:
    """The reciprocal of `norm3d(a, b, c)`."""
    return 1.0 / norm3d(a, b, c)
