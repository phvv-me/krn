from ...frontend.kernel import kernel
from ...types.numbers.floating import f64
from ._sin_cos_f64_lanes import _sin_cos_f64_lanes


@kernel
def _sin_f64_lanes[D: f64](x: D) -> f64:
    """The sine in f64 with no call and no branch, for SIMD lanes: within 0.89 places up to a size of 1e6.

    The sine of the pair `_sin_cos_f64_lanes` computes. A zero is returned as it is, and an infinity or a NaN gives
    a NaN; the caller keeps its other route past 1e6."""
    sine, _ = _sin_cos_f64_lanes(x)
    return sine
