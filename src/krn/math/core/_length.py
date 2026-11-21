from ... import math
from ...frontend.kernel import kernel
from ...types.numbers.floating import fp


@kernel
def _length[F: fp](largest: F, total: F, plain: F) -> F:
    """The length of values from their largest size and their scaled squares.

    `total` is the sum of the squares, each divided by `largest` squared. Where the largest size is zero the length is
    `plain`, the sum of the sizes: zero for zeros, and a NaN beside a NaN, which the largest size passes over."""
    return plain if largest == 0.0 else largest * math.sqrt(total)
