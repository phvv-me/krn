"""Warp operations whose participant mask reads the lane index: the refused form of a `mask=`, whose lanes must share
it. The ballot of a lane predicate is the shared mask the admitted form uses, and a sub-warp tile's shuffle is admitted,
since the library's tile mask is the same for every lane of its tile."""

from krn import Vector, cg, grid, kernel, warp
from krn import types as T


@kernel
def tile_shuffle(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    tile = cg.tiled_partition(cg.this_thread_block(), 8)
    i = grid.thread_rank()
    out[i] = tile.shfl_xor(x[i], 1)


@kernel
def lane_mask_exchange(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    m = warp.lane()
    out[i] = warp.shfl(x[i], 0, mask=m)


@kernel
def shared_mask_exchange(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    m = warp.ballot(warp.lane() < 4)
    out[i] = warp.shfl(x[i], 0, mask=m)
