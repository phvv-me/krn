from ...types.numbers.integer import u32
from ..declarations import intercepted_by_capture
from ..scopes import Dim3


def block_rank() -> u32:
    """Linear rank of this block inside its cluster."""
    intercepted_by_capture("cluster.block_rank")


def num_blocks() -> u32:
    """Blocks in this cluster."""
    intercepted_by_capture("cluster.num_blocks")


def dim_blocks() -> Dim3:
    """Blocks per axis of the cluster."""
    intercepted_by_capture("cluster.dim_blocks")


def block_index() -> Dim3:
    """Position of this block's cluster along each axis of the grid."""
    intercepted_by_capture("cluster.block_index")


def arrive() -> None:
    """Signal this thread's arrival at the cluster barrier without waiting, so it can work until `wait`."""
    intercepted_by_capture("cluster.arrive")


def wait() -> None:
    """Wait until every thread of every block of the cluster has arrived, then read the cluster's memory."""
    intercepted_by_capture("cluster.wait")


def sync() -> None:
    """A barrier for every thread of every block of the cluster: `arrive` then `wait`."""
    intercepted_by_capture("cluster.sync")
