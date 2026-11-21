from ... import math
from ..._internals.operation import operation
from ...types.numbers.integer import i32, u32


@operation
def fns(mask: u32, base: u32, offset: i32) -> u32:
    """The position of the n-th set bit of `mask` counted from bit `base`, as CUDA's __fns: upward for a positive
    `offset` and downward for a negative one, with the bit at `base` counted first. A zero `offset` gives `base`
    when its bit is set. No such bit gives 0xFFFFFFFF. `base` is read modulo 32."""
    start = (base & 31).to(i32)
    step = math.where(offset < 0, -1, 1)
    wanted = math.where(offset < 0, -offset, offset) - 1
    found = u32(0xFFFFFFFF)
    position = start
    count = wanted
    for _ in range(32):
        inside = position >= 0 and position < 32
        probe = math.where(inside, position, 0).to(u32)
        hit = inside and ((mask >> probe) & 1) == 1 and found == 0xFFFFFFFF
        found = math.where(hit and count == 0, probe, found)
        count = math.where(hit, count - 1, count)
        position = position + step
    at_base = math.where(((mask >> start.to(u32)) & 1) == 1, start.to(u32), u32(0xFFFFFFFF))
    return math.where(offset == 0, at_base, found)
