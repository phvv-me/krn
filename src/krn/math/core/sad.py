from ... import math
from ..._internals.operation import operation
from ...types.numbers.integer import i32, u32


@operation
def sad(x: i32, y: i32, z: u32) -> u32:
    """|x - y| + z modulo 2**32, the sum of an absolute difference of two signed integers and an unsigned one, as
    CUDA's __sad. The difference is formed in u32, which holds the distance of any 2 values of i32."""
    return math.where(x > y, x.to(u32) - y.to(u32), y.to(u32) - x.to(u32)) + z
