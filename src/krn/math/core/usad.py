from ... import math
from ..._internals.operation import operation
from ...types.numbers.integer import u32


@operation
def usad(x: u32, y: u32, z: u32) -> u32:
    """|x - y| + z modulo 2**32 for unsigned integers, as CUDA's __usad."""
    return math.where(x > y, x - y, y - x) + z
