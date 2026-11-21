from ..._internals.operation import operation
from ...types import f32, u32
from .bitcast import bitcast


@operation
def uint_as_float(x: u32) -> f32:
    """The bits of an unsigned 32-bit integer read as a float32, as CUDA's __uint_as_float: `bitcast(x, f32)`."""
    return bitcast(x, f32)
