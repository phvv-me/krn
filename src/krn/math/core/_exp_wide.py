from ... import math
from ...frontend.kernel import kernel
from ...types.numbers.floating import f32, f64
from ._exp_double import _exp_double


@kernel
def _exp_wide[F: f32](x: F) -> f32:
    """e**x of an f32 with no call and no branch, computed in f64 and rounded once: within 0.503 places of f32.

    The f64 kernel takes x held inside the range where an f32 result is neither zero nor an infinity for sure, and
    the one rounding to f32 gives the subnormal results and the infinity past the largest float as the conversion
    does. A NaN is returned as it is."""
    d = math.clip(math.where(x == x, x, 0.0), -104.0, 89.0).to(f64)
    return math.where(x == x, _exp_double(d).to(f32), x)
