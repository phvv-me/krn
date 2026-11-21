from ..._internals.operation import operation
from ...types import f32, i32
from .bitcast import bitcast


@operation
def int_as_float(x: i32) -> f32:
    """The bits of a signed 32-bit integer read as a float32, as CUDA's __int_as_float: `bitcast(x, f32)`."""
    return bitcast(x, f32)
