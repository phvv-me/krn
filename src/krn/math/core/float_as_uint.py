from ._base import f32, operation, u32
from .bitcast import bitcast


@operation
def float_as_uint(x: f32) -> u32:
    """The bits of a float32 read as an unsigned 32-bit integer, as CUDA's __float_as_uint: `bitcast(x, u32)`."""
    return bitcast(x, u32)
