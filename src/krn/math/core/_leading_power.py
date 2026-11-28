from ._base import fp, i32, operation


@operation
def _leading_power[F: fp](n: i32 | int, x: F) -> F:
    """The infinity of x**n at an infinite x: +inf for an even n, and x itself for an odd n."""
    return x * x * 1.0 if n % 2 == 0 else x * 1.0
