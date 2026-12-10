import numpy as np

import krn
from krn import Blocks
from krn.facts.targets import Apple

from ..helpers.warp_kernels import (
    CASES,
    FULL,
    _warp_totals,
    refused_by_name,
    refused_on_one_lane,
    shuffles,
    sum_under_warp_branch,
)

PARTIAL = 40


def test_warp_sum_is_exact_at_each_integer_width_on_every_device() -> None:
    rng = np.random.default_rng(17)
    for device in krn.devices():
        with device:
            for fn, dtype in CASES:
                info = np.iinfo(dtype)
                values = rng.integers(info.min, info.max, size=FULL, dtype=dtype, endpoint=True)
                out = np.zeros(FULL, dtype)
                if device.target.warp_size == 1:
                    refused_on_one_lane(device, "warp.sum", fn, values, out, launch=Blocks(1, threads=FULL))
                    continue
                if not shuffles(device):
                    refused_by_name(device, "warp.sum", fn, values, out, launch=Blocks(1, threads=FULL))
                    continue
                fn(values, out, launch=Blocks(1, threads=FULL))
                expected = _warp_totals(values, dtype, device.target.warp_size)
                assert np.array_equal(out, expected), (device, dtype, out[:4], expected[:4])


def test_warp_sum_totals_the_active_lanes_of_a_partial_simdgroup_on_apple() -> None:
    rng = np.random.default_rng(23)
    for device in krn.devices():
        with device:
            if not isinstance(device.target, Apple):
                continue
            for fn, dtype in CASES:
                info = np.iinfo(dtype)
                values = rng.integers(info.min, info.max, size=PARTIAL, dtype=dtype, endpoint=True)
                out = np.zeros(PARTIAL, dtype)
                fn(values, out, launch=Blocks(1, threads=PARTIAL))
                width = device.target.warp_size
                expected = _warp_totals(values, dtype, width)
                assert np.array_equal(out, expected), (device, dtype, out[width:], expected[width:])


def test_a_branch_that_a_whole_warp_takes_around_warp_sum_is_accepted_on_every_device() -> None:
    values = np.arange(1, FULL + 1, dtype=np.int32)
    for device in krn.devices():
        with device:
            out = np.zeros(FULL, np.int32)
            if device.target.warp_size == 1:
                refused_on_one_lane(
                    device, "warp.sum", sum_under_warp_branch, values, out, launch=Blocks(1, threads=FULL)
                )
                continue
            if not shuffles(device):
                refused_by_name(device, "warp.sum", sum_under_warp_branch, values, out, launch=Blocks(1, threads=FULL))
                continue
            sum_under_warp_branch(values, out, launch=Blocks(1, threads=FULL))
            width = device.target.warp_size
            assert np.array_equal(out[:width], np.full(width, values[:width].sum(), np.int32)), (device, out[:4])
            assert not out[width:].any(), (device, out[width : width + 4])
