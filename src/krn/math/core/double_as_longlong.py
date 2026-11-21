from ..._internals.operation import operation
from ...types import f64, i64
from .bitcast import bitcast


@operation
def double_as_longlong(x: f64) -> i64:
    """The bits of a float64 read as a signed 64-bit integer, as CUDA's __double_as_longlong: `bitcast(x, i64)`."""
    return bitcast(x, i64)
