from ._base import f32, kernel


@kernel
def inverse_lerp(start: f32, stop: f32, value: f32) -> f32:
    """The interpolation fraction, or zero for coincident endpoints."""
    return (value - start) / (stop - start) if start != stop else f32(0.0)
