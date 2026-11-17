"""The grid: its shape (`gridDim`), the linear ranks of the calling thread and block, and the grid barrier.

Ranks are linear over x, y and z with x varying fastest (`grid_group::thread_rank()` of Cooperative Groups), so
`grid.thread_rank()` is the index of one item per thread whatever the launch shape. Capture lowers every call here at
its call site, so each body refuses the host call by name."""

from krn.types.numbers.integer import u32, u64

from ..declarations import intercepted_by_capture
from ..scopes import Dim3


def dim() -> Dim3:
    """Blocks per axis of the grid."""
    intercepted_by_capture("grid.dim")


def num_threads() -> u64:
    """Number of threads over every block and axis of the grid."""
    intercepted_by_capture("grid.num_threads")


def num_blocks() -> u32:
    """Number of blocks over all three axes."""
    intercepted_by_capture("grid.num_blocks")


def block_rank() -> u32:
    """Linear block rank, with x varying fastest."""
    intercepted_by_capture("grid.block_rank")


def thread_rank() -> u64:
    """Linear thread rank over every block and axis of the grid."""
    intercepted_by_capture("grid.thread_rank")


def sync() -> None:
    """A barrier for the whole grid. It needs a cooperative launch, where every block is resident at once.

    The NVIDIA text is a sense-reversing barrier over the launch's workspace, a u32 arrival count and a u32 generation:
    the last block to arrive resets the count and bumps the generation, and the others spin until it moves. Every block
    must reach it, and the launch keeps the grid within what the device holds. Apple and CPU targets refuse it."""
    intercepted_by_capture("grid.sync")
