from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._hermite_he import _hermite_he


@operation
def hermitenorm[F: fp](n: i32 | int, x: F) -> F:
    """The probabilists' Hermite polynomial He_n(x); scipy's eval_hermitenorm(n, x)."""
    return _hermite_he(n, x)
