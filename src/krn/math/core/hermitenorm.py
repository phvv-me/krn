from ._base import fp, i32, operation
from ._hermite_he import _hermite_he


@operation
def hermitenorm[F: fp](n: i32 | int, x: F) -> F:
    """The probabilists' Hermite polynomial He_n(x); scipy's eval_hermitenorm(n, x)."""
    return _hermite_he(n, x)
