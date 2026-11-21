from ...frontend.iteration import sum
from ...frontend.kernel import kernel
from ...frontend.memory import Vector
from ...types import f32, u32


@kernel
def mean(x: Vector[f32], start: u32 | int, stop: u32 | int) -> f32:
    """An empty row gives NaN (0/0), matching es-toolkit."""
    return sum(x[i] for i in range(start, stop)) / f32(stop - start)
