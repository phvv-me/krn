from ._base import f32, kernel


@kernel
def in_range(value: f32, minimum: f32, maximum: f32) -> bool:
    """Include the lower bound and exclude the upper bound."""
    return minimum <= value and value < maximum
