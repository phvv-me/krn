from ..._internals.operation import operation
from ...types.numbers.integer import i32
from ._absolute_difference import _absolute_difference


@operation
def vsads(a: i32, b: i32, c: i32) -> i32:
    """The sum of the absolute differences of the four signed bytes of a and b, plus c, modulo 2**32, as CUDA's
    __vsads4."""
    return (
        c
        + _absolute_difference((a << 24) >> 24, (b << 24) >> 24)
        + _absolute_difference((a << 16) >> 24, (b << 16) >> 24)
        + _absolute_difference((a << 8) >> 24, (b << 8) >> 24)
        + _absolute_difference(a >> 24, b >> 24)
    )
