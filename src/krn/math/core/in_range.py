from ...frontend.kernel import kernel
from ...types import f32


@kernel
def in_range(value: f32, minimum: f32, maximum: f32):
    """Include the lower bound and exclude the upper bound."""
    return minimum <= value and value < maximum
