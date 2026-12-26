"""Cooperative copies between registers and shared memory."""

from .. import T, Vector, block, kernel
from ..types import u32


@kernel
def stage_columns[E: T.Scalar](scratch: Vector[E], values: tuple[E, ...]) -> None:
    """Give each column stripe a disjoint, lane-contiguous slice of shared memory."""
    for i, value in enumerate(values):
        scratch[block.thread_rank() + u32(i) * block.num_threads()] = value
