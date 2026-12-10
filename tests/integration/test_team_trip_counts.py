import numpy as np
import pytest

import krn
from krn import Blocks, Matrix, T, block, cg, kernel, warp
from krn.errors import CaptureError


@kernel
def warp_chunks(x: Matrix[T.f32], out: Matrix[T.f32], lanes: int) -> None:
    """Each warp's sum of chunks of its block's row.

    A warp takes every `lanes // warp.size()`-th warp-wide chunk from its own index on."""
    team = cg.tiled_partition(cg.this_thread_block(), warp.size())
    row, width = block.index().x, warp.size()
    total = 0.0
    for chunk in range(team.meta_group_rank(), -(-x.shape[1] // width), lanes // width):
        column = chunk * width + team.thread_rank()
        total += team.reduce(x[row, min(column, x.shape[1] - 1)] if column < x.shape[1] else 0.0, cg.plus)
    if team.thread_rank() == 0:
        out[row, team.meta_group_rank()] = total


@kernel
def lane_chunks(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    team = cg.tiled_partition(cg.this_thread_block(), warp.size())
    total = 0.0
    for column in range(team.thread_rank(), x.shape[1], warp.size()):
        total += team.reduce(x[block.index().x, column], cg.plus)
    out[block.index().x, 0] = total


def test_a_loop_whose_trip_count_follows_the_warp_index_runs_the_warp_reduce_inside_on_every_device() -> None:
    data = np.random.default_rng(0).standard_normal((5, 1000)).astype(np.float32)
    for device in krn.devices():
        lanes = device.target.block_lanes(256)
        out = krn.zeros((5, max(1, lanes // device.target.warp_size)), dtype=T.f32, device=device)
        warp_chunks(krn.tensor(data, device=device), out, lanes, launch=Blocks(5, threads=lanes))
        np.testing.assert_allclose(out.numpy().sum(axis=1), data.astype(np.float64).sum(axis=1), rtol=1e-5, atol=1e-4)


def test_a_loop_whose_trip_count_follows_the_lane_is_refused_around_a_warp_reduce_on_every_device() -> None:
    for device in (d for d in krn.devices() if d.target.warp_size > 1):
        x, out = krn.zeros((2, 100), dtype=T.f32, device=device), krn.zeros((2, 1), dtype=T.f32, device=device)
        with pytest.raises(CaptureError, match="trip count some threads do not share"):
            lane_chunks(x, out, launch=Blocks(2, threads=device.target.warp_size))
