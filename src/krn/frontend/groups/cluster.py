"""The thread block cluster of sm_90a and later: blocks that run together and can reach each other's shared memory.

The names are those of `cooperative_groups::this_cluster()`. Only the barrier, the ranks and the dimensions are lowered;
distributed shared memory (`map_shared_rank`) needs a pointer value the language does not have. A target without
`Feature.CLUSTERS` refuses these calls at capture, and a cluster needs a cluster launch. Capture lowers every call here
at its call site, so each body refuses the host call by name."""

from krn.types.numbers.integer import u32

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
