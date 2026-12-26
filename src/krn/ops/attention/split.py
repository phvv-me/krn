"""Workspace shared by attention kernels that partition keys."""

from ...frontend.memory import Tensor, empty
from ...types.numbers.floating import f32
from ..held import private_workspace

type Ranges = tuple[Tensor, Tensor | None]


def partial_states(out: Tensor, parts: int) -> Ranges:
    """Where the key ranges of each row leave their sums, and their largest scores and masses.

    The sums of range `p` of row `r` lie at row `r * parts + p`. One range writes `out` itself."""
    if parts == 1:
        return out, None
    batch, heads, rows, width = out.shape
    states = empty((batch, heads, rows * parts, width), dtype=f32, device=out.device)
    stats = empty((batch, heads, rows, parts, 2), dtype=f32, device=out.device)
    private_workspace(states, stats)
    return states, stats
