from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp


@operation
def _leading_power[F: fp](n: i32 | int, x: F) -> F:
    """The infinity of x**n at an infinite x: +inf for an even n, and x itself for an odd n."""
    return x * x * 1.0 if n % 2 == 0 else x * 1.0
