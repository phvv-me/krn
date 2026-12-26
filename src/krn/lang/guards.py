"""Record uniform choices without atomics or an extra kernel."""

from .. import Matrix, block, grid, kernel, warp
from ..types import u32


@kernel
def mark_guard(marks: Matrix[u32], passed: bool, groups: int = 1, slot=0) -> None:
    """Write once per block or equal-sized group. Zero means no writer ran."""
    count = u32(groups)
    size = block.num_threads() // count
    tid = block.thread_rank()
    if tid % size == 0:
        marks[slot, grid.block_rank() * count + tid // size] = u32(1) if passed else u32(2)


@kernel
def mark_lanes(marks: Matrix[u32], passed: bool, slot=0, active=True) -> None:
    """Record one choice per lane. All 32 lanes must participate."""
    yes = u32(warp.ballot(active and passed))
    no = u32(warp.ballot(active and not passed))
    tid = block.thread_rank()
    if tid % 32 == 0:
        word = grid.block_rank() * (block.num_threads() // 32) + tid // 32
        marks[2 * slot, word] = yes
        marks[2 * slot + 1, word] = no
