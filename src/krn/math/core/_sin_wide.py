from ._base import f32, kernel
from ._sin_cos_wide import _sin_cos_wide


@kernel
def _sin_wide[F: f32](x: F) -> f32:
    """The sine of an f32 with no call and no branch, reduced in f64: within 0.53 places of f32 up to a size of 1e15."""
    sine, _ = _sin_cos_wide(x)
    return sine.to(f32)
