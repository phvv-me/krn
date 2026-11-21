from ...frontend.kernel import kernel
from ...types.numbers.floating import f32
from ._sin_cos_lanes import _sin_cos_lanes


@kernel
def _sin_lanes[F: f32](x: F) -> f32:
    """The sine in f32 with no call and no branch, so a loop over it runs in SIMD lanes, for a size up to 2**18.

    The sine of the pair `_sin_cos_lanes` computes: within 1.49 places at every f32 value from 2**-2 to 2**18. A zero
    is returned as it is, and an infinity or a NaN gives a NaN."""
    sine, _ = _sin_cos_lanes(x)
    return sine
