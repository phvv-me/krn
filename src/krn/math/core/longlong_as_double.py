from ..._internals.operation import operation
from ...types import f64, i64
from .bitcast import bitcast


@operation
def longlong_as_double(x: i64) -> f64:
    """The bits of a signed 64-bit integer read as a float64, as CUDA's __longlong_as_double: `bitcast(x, f64)`."""
    return bitcast(x, f64)
