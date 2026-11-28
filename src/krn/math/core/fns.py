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
    wanted = (-offset if offset < 0 else offset) - 1
    found = u32(0xFFFFFFFF)
    position = start
    count = wanted
    for _ in range(32):
        inside = position >= 0 and position < 32
        probe = math.where(inside, position, 0).to(u32)
        hit = inside and ((mask >> probe) & 1) == 1 and found == 0xFFFFFFFF
        found = probe if hit and count == 0 else found
        count = count - 1 if hit else count
        position = position + step
    at_base = start.to(u32) if ((mask >> start.to(u32)) & 1) == 1 else u32(0xFFFFFFFF)
    return at_base if offset == 0 else found
