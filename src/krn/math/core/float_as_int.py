from ._base import f32, i32, operation
from .bitcast import bitcast


@operation
def float_as_int(x: f32) -> i32:
    """The bits of a float32 read as a signed 32-bit integer, as CUDA's __float_as_int: `bitcast(x, i32)`."""
    return bitcast(x, i32)
