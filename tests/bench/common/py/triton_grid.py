import triton
import triton.language as tl


def grids(count):
    """Cover independent tiles within CUDA's x-axis launch limit."""
    max_blocks = 2**31 - 1
    for first in range(0, count, max_blocks):
        yield (min(count - first, max_blocks),), first


@triton.jit
def tile_id(first: tl.constexpr):
    return tl.program_id(0).to(tl.int64) + first
