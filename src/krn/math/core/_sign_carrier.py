from ._base import fp, kernel


@kernel
def _sign_carrier[F: fp](a: F, b: F, c: F) -> F:
    """A float with the sign of the exact sum a + b + c, and zero exactly when the sum is zero."""
    total = a + b
    bb = total - a
    low = (a - (total - bb)) + (b - bb)
    partial = c + low
    bb = partial - c
    dropped = (c - (partial - bb)) + (low - bb)
    partial_total = partial + total
    bb = partial_total - partial
    dropped_total = (partial - (partial_total - bb)) + (total - bb)
    return partial_total if partial_total != 0.0 else dropped_total if dropped_total != 0.0 else dropped
