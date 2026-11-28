from ._base import f32, kernel
from ._sin_cos_lanes import _sin_cos_lanes


@kernel
def _sin_lanes[F: f32](x: F) -> f32:
    """The sine in f32 with no call and no branch, so a loop over it runs in SIMD lanes, for a size up to 2**18."""
    sine, _ = _sin_cos_lanes(x)
    return sine
