from ._base import fp, kernel


@kernel
def _two_sum[F: fp](a: F, b: F) -> tuple[F, F]:
    """The rounded sum of a and b and its exact error."""
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)
