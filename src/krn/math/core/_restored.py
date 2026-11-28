from ._base import fp, math, operation


@operation
def _restored[F: fp](value: F, scaled: F) -> F:
    """`value` times 2**scaled, the power of two a recurrence divided its terms by."""
    half = math.exp2(scaled * 0.5)
    return value if value == 0.0 else value * half * half
