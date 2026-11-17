"""The collectives of `warp` and `block` on every device `krn.devices()` lists. A collective under a branch that some
threads of its group skip is refused at capture, by its own name, and the same collective under a branch that a whole
warp takes is accepted and exact. A device without warp shuffles refuses each collective before any launch, and the
test asserts that named refusal on that device rather than skipping it."""

import re

import numpy as np
import pytest

import krn
from krn import Blocks, Vector, block, grid, kernel, warp
from krn import types as T
from krn.errors import CaptureError
from krn.frontend.kernel import Kernel
from tests.helpers.warp_kernels import FULL, _warp_totals, refused_by_name, refused_on_one_lane, shuffles


@kernel
def sum_under_thread_branch(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    i = grid.thread_rank()
    if x[i] > 3:
        out[i] = warp.sum(x[i])


@kernel
def exclusive_sum_under_thread_branch(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    i = grid.thread_rank()
    if x[i] > 3:
        out[i] = warp.exclusive_sum(x[i])


@kernel
def argmax_under_thread_branch(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    i = grid.thread_rank()
    if x[i] > 3:
        best, _ = warp.argmax(x[i], warp.lane())
        out[i] = best


@kernel
def block_sum_under_thread_branch(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    i = grid.thread_rank()
    if x[i] > 3:
        out[i] = block.sum(x[i])


@kernel
def sum_under_warp_branch(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    i = grid.thread_rank()
    if warp.index() == 0:
        out[i] = warp.sum(x[i])


@kernel
def exclusive_sum_u32(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    i = grid.thread_rank()
    out[i] = warp.exclusive_sum(x[i])


@kernel
def block_sum_u32(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    i = grid.thread_rank()
    out[i] = block.sum(x[i])


def _values(seed: int) -> np.ndarray:
    info = np.iinfo(np.uint32)
    return np.random.default_rng(seed).integers(info.min, info.max, size=FULL, dtype=np.uint32, endpoint=True)


@pytest.mark.parametrize(
    ("kernel_fn", "name"),
    [
        (sum_under_thread_branch, "warp.sum"),
        (exclusive_sum_under_thread_branch, "warp.exclusive_sum"),
        (argmax_under_thread_branch, "warp.argmax"),
        (block_sum_under_thread_branch, "block.sum"),
    ],
)
def test_a_collective_under_a_thread_dependent_branch_is_refused_at_capture_by_name_on_every_device(
    kernel_fn: Kernel[..., None], name: str
) -> None:
    x = _values(31)
    for device in krn.devices():
        if device.target.warp_size == 1 and name.startswith("warp."):
            refused_on_one_lane(device, name, kernel_fn, x, np.zeros(FULL, np.uint32), launch=Blocks(1, threads=FULL))
            continue
        if not shuffles(device):
            refused_by_name(device, name, kernel_fn, x, np.zeros(FULL, np.uint32), launch=Blocks(1, threads=FULL))
            continue
        with pytest.raises(CaptureError, match=rf"`{re.escape(name)}` joins a barrier or a collective"):
            kernel_fn[device](x, np.zeros(FULL, np.uint32), launch=Blocks(1, threads=FULL))


@pytest.mark.receipt(case="reconcile-reductions", level="device")
def test_warp_sum_under_a_branch_a_whole_warp_takes_is_exact_for_u32_on_every_device(
    request: pytest.FixtureRequest,
) -> None:
    values = _values(37)
    for device in krn.devices():
        request.node.user_properties.append(("krn.device", device.target.arch))
        out = np.zeros(FULL, np.uint32)
        if device.target.warp_size == 1:
            refused_on_one_lane(device, "warp.sum", sum_under_warp_branch, values, out, launch=Blocks(1, threads=FULL))
            continue
        if not shuffles(device):
            refused_by_name(device, "warp.sum", sum_under_warp_branch, values, out, launch=Blocks(1, threads=FULL))
            continue
        sum_under_warp_branch[device](values, out, launch=Blocks(1, threads=FULL))
        width = device.target.warp_size
        expected = _warp_totals(values, np.uint32, width)
        assert np.array_equal(out[:width], expected[:width]), (device, out[:4])
        assert not out[width:].any(), (device, out[width : width + 4])


@pytest.mark.receipt(case="reconcile-reductions", level="device")
def test_warp_exclusive_sum_is_exact_for_u32_on_every_device(request: pytest.FixtureRequest) -> None:
    values = _values(41)
    for device in krn.devices():
        request.node.user_properties.append(("krn.device", device.target.arch))
        out = np.zeros(FULL, np.uint32)
        if device.target.warp_size == 1:
            refused_on_one_lane(
                device, "warp.exclusive_sum", exclusive_sum_u32, values, out, launch=Blocks(1, threads=FULL)
            )
            continue
        if not shuffles(device):
            refused_by_name(
                device, "warp.exclusive_sum", exclusive_sum_u32, values, out, launch=Blocks(1, threads=FULL)
            )
            continue
        exclusive_sum_u32[device](values, out, launch=Blocks(1, threads=FULL))
        width = device.target.warp_size
        expected = np.zeros(FULL, np.uint32)
        for start in range(0, FULL, width):
            segment = values[start : start + width]
            expected[start + 1 : start + width] = np.cumsum(segment[:-1], dtype=np.uint32)
        assert np.array_equal(out, expected), (device, out[:4], expected[:4])


@pytest.mark.receipt(case="reconcile-reductions", level="device")
def test_block_sum_is_exact_for_u32_in_every_thread_on_every_device(request: pytest.FixtureRequest) -> None:
    values = _values(43)
    expected = np.full(FULL, values.sum(dtype=np.uint32), np.uint32)
    for device in krn.devices():
        request.node.user_properties.append(("krn.device", device.target.arch))
        out = np.zeros(FULL, np.uint32)
        if not shuffles(device):
            refused_by_name(device, "block.sum", block_sum_u32, values, out, launch=Blocks(1, threads=FULL))
            continue
        block_sum_u32[device](values, out, launch=Blocks(1, threads=FULL))
        assert np.array_equal(out, expected), (device, out[:4], expected[:4])
