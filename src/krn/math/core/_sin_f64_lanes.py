from ._base import f64, kernel
from ._sin_cos_f64_lanes import _sin_cos_f64_lanes


@kernel
def _sin_f64_lanes[D: f64](x: D) -> f64:
    """The sine in f64 with no call and no branch, for SIMD lanes: within 0.89 places up to a size of 1e6."""
    sine, _ = _sin_cos_f64_lanes(x)
    return sine
