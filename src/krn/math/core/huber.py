from ._base import Binary, fp, math, operation


@Binary
@operation
def huber[F: fp](delta: F, r: F) -> F:
    """Huber's loss: r * r / 2 for |r| at most delta, delta * (|r| - delta / 2) beyond; infinity for a negative delta
    (scipy huber)."""
    return math.where(
        delta < 0.0,
        math.inf,
        0.5 * r * r if math.abs(r) <= delta else delta * (math.abs(r) - 0.5 * delta),
    )
