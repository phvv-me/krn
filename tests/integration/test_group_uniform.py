"""Group-uniform collectives on every device `krn.devices()` lists. A collective may sit under a branch only when every
lane of its group takes that branch, or when the program names the participants with an explicit `mask=` whose lanes
are computed from data. A warp collective under a lane branch is refused by name at capture. Each admitted kernel is
checked against NumPy, with the warp of each device as the group. Coalesced groups are not here: their lowering is the
NVIDIA-only `activemask`, so Apple refuses them by name at launch (group-metal is deferred)."""

import numpy as np
import pytest

import krn
from krn import Blocks, Vector, grid, kernel, warp
from krn import types as T
from krn.debug import capture
from krn.errors import CaptureError, TargetError
from krn.facts import catalog


@kernel
def warp_zero_sums(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if warp.index() == 0:
        out[0] = warp.sum(x[i])


@kernel
def uniform_local_sums(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    w = warp.index()
    if w == 0:
        out[0] = warp.sum(x[i])


@kernel
def data_masked_exchange(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    m = warp.ballot(x[i] > 0)
    if x[i] > 0:
        out[i] = warp.shfl_xor(x[i], 1, mask=m)


@kernel
def lane_vote_exchange(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    m = warp.ballot(warp.lane() < 4)
    if warp.lane() < 4:
        out[i] = warp.shfl_xor(x[i], 1, mask=m)


@kernel
def lane_branch_sum(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if warp.lane() < 4:
        out[i] = warp.sum(x[i])


@kernel
def active_lanes(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if x[i] > 0:
        out[i] = warp.shfl_xor(x[i], 1, mask=warp.active_mask())


def test_a_warp_uniform_branch_admits_a_warp_sum_on_every_device() -> None:
    """A warp of several lanes admits the warp sum under a uniform branch. The one-lane CPU warp (warp size 1) has no
    lanes to sum, so it refuses the sum by name, with the way out, and the launch never runs."""
    for device in krn.devices():
        threads = 2 * device.target.warp_size
        x = np.arange(1, threads + 1, dtype=np.float32)
        for entry in (warp_zero_sums, uniform_local_sums):
            out = np.zeros(threads, np.float32)
            if device.target.warp_size == 1:
                with pytest.raises(TargetError, match=r"one-lane warp(?s:.*)Instead: sum the tensor with"):
                    entry[device](x, out, launch=Blocks(1, threads=threads))
                continue
            entry[device](x, out, launch=Blocks(1, threads=threads))
            want = float(x[: device.target.warp_size].sum())
            assert out[0] == want, (entry, device, out[0], want)


def test_a_data_dependent_mask_names_its_participants_and_exchanges_on_every_device() -> None:
    for device in krn.devices():
        width = device.target.warp_size
        threads = 2 * width
        x = np.arange(1, threads + 1, dtype=np.float32)
        out = np.zeros(threads, np.float32)
        data_masked_exchange[device](x, out, launch=Blocks(1, threads=threads))
        lanes = np.arange(threads)
        partner = lanes - lanes % width + ((lanes % width) ^ 1) % width
        np.testing.assert_array_equal(out, x[partner], err_msg=f"lane partners on {device}")


def test_a_lane_vote_names_its_participants_under_a_lane_branch_on_every_device() -> None:
    for device in krn.devices():
        width = device.target.warp_size
        threads = 2 * width
        x = np.arange(1, threads + 1, dtype=np.float32)
        out = np.zeros(threads, np.float32)
        lane_vote_exchange[device](x, out, launch=Blocks(1, threads=threads))
        lanes = np.arange(threads)
        inside = lanes % width < 4
        partner = lanes - lanes % width + ((lanes % width) ^ 1) % width
        np.testing.assert_array_equal(out[inside], x[partner][inside], err_msg=f"lane vote on {device}")


def test_a_warp_sum_under_a_lane_branch_is_refused_by_name_on_every_device() -> None:
    """Under a lane branch the warp sum must reach every lane, so a warp of several lanes refuses it at capture. On the
    one-lane CPU warp the sum is refused for having no lanes to combine, which is named the same way."""
    for device in krn.devices():
        if device.target.warp_size == 1:
            with pytest.raises(TargetError, match="one-lane warp"):
                capture(lane_branch_sum, target=device.target)
            continue
        with pytest.raises(CaptureError, match="must reach it"):
            capture(lane_branch_sum, target=device.target)


def test_active_mask_is_refused_at_capture_where_the_catalog_has_no_lowering() -> None:
    entry = catalog.BY_NAME["warp.active_mask"]
    for device in krn.devices():
        if entry.available_on(device.target):
            capture(active_lanes, target=device.target)
        else:
            with pytest.raises(TargetError, match="Metal has no spelling for the NVIDIA lane mask"):
                capture(active_lanes, target=device.target)
