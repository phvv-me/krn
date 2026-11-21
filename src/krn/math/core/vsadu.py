from ..._internals.operation import operation
from ...types.numbers.integer import u32
from ._absolute_difference import _absolute_difference


@operation
def vsadu(a: u32, b: u32, c: u32) -> u32:
    """The sum of the absolute differences of the four bytes of a and b, plus c, modulo 2**32, as CUDA's __vsadu4."""
    return (
        c
        + _absolute_difference(a & 255, b & 255)
        + _absolute_difference((a >> 8) & 255, (b >> 8) & 255)
        + _absolute_difference((a >> 16) & 255, (b >> 16) & 255)
        + _absolute_difference(a >> 24, b >> 24)
    )
