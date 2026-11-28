from ...types.numbers.integer import u32, u64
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
    """A barrier for the whole grid. It needs a cooperative launch, where every block is resident at once."""
    intercepted_by_capture("grid.sync")
