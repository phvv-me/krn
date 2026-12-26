from ._base import fp, kernel, math


@kernel
def _two_prod[F: fp](a: F, b: F | float) -> tuple[F, F]:
    """The rounded product of a and b and its exact error, by a fused multiply-add."""
    p = a * b
    return p, math.fma(a, b, -p)
