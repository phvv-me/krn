from ._base import fp, operation


@operation
def _hermite_start[F: fp](x: F) -> F:
    """The orthonormal Hermite function p_0 = pi**(-1/4) of weight e**(-x**2): the start of the recurrence."""
    return x * 0.0 + 0.7511255444649425
