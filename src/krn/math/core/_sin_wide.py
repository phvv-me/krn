from ...frontend.kernel import kernel
from ...types.numbers.floating import f32
from ._sin_cos_wide import _sin_cos_wide


@kernel
def _sin_wide[F: f32](x: F) -> f32:
    """The sine of an f32 with no call and no branch, reduced in f64: within 0.53 places of f32 up to a size of 1e15.

    The sine of the f64 kernel, rounded once. A zero is returned as it is, and an infinity or a NaN gives a NaN.
    Past 1e15 the reduction has no whole number of quarter turns, so the caller keeps its other route."""
    sine, _ = _sin_cos_wide(x)
    return sine.to(f32)
