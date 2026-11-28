from ._base import f32, kernel


@kernel
def lerp(start: f32, stop: f32, fraction: f32) -> f32:
    """Linear interpolation, permitting extrapolation when the fraction is outside [0, 1]."""
    return start + (stop - start) * fraction
