from ._base import fp, math, operation


@operation
def _erf_step[F: fp](x: F, a: F) -> F:
    """One Newton step from x toward erf(x) = a, for |a| up to one half, where erf resolves the step; a step that is
    not finite keeps x."""
    stepped = x - (math.erf(x) - a) / (1.1283791670955126 * math.exp(-x * x))
    return stepped if math.isfinite(stepped) else x
