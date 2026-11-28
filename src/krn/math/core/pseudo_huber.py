from ._base import Binary, fp, math, operation


@Binary
@operation
def pseudo_huber[F: fp](delta: F, r: F) -> F:
    """The pseudo-Huber loss, delta**2 * (sqrt(1 + (r / delta)**2) - 1), computed without overflow or cancellation: as
    |r| squared over 1 + sqrt(1 + (r / delta)**2) inside |r| < delta, and as delta * |r| over sqrt(1 + (delta / r)**2) +
    delta / |r| beyond."""
    t = math.abs(r) / delta
    s = delta / math.abs(r)
    near = math.abs(r) * (math.abs(r) / (1.0 + math.sqrt(1.0 + t * t)))
    far = math.abs(r) * (delta / (math.sqrt(1.0 + s * s) + s))
    finite = near if math.abs(r) < delta else far
    return math.where(
        delta < 0.0,
        math.inf,
        math.where(delta == 0.0 or r == 0.0, 0.0, math.where(math.isfinite(delta), finite, math.nan)),
    )
