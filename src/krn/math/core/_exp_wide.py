from ._base import f32, f64, kernel, math
from ._exp_double import _exp_double


@kernel
def _exp_wide[F: f32](x: F) -> f32:
    """e**x of an f32 with no call and no branch, computed in f64 and rounded once: within 0.503 places of f32."""
    d = math.clip(math.where(x == x, x, 0.0), -104.0, 89.0).to(f64)
    return _exp_double(d).to(f32) if x == x else x
