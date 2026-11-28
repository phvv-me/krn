from ._base import fp, kernel, math


@kernel
def _length[F: fp](largest: F, total: F, plain: F) -> F:
    """The length of values from their largest size and their scaled squares."""
    return plain if largest == 0.0 else largest * math.sqrt(total)
