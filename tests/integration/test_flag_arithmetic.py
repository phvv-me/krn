import numpy as np

import krn
from krn import Blocks

from ..kernels import flags as kernels


def _whole_numbers(*shape: int) -> np.ndarray:
    return np.round(np.random.default_rng(1224).standard_normal(shape) * 4).astype(np.float32)


def test_tiles_blocks_and_warps_count_the_flags_they_sum_on_every_device() -> None:
    x = _whole_numbers(12, 8)
    for device in krn.devices():
        with device:
            count, inside, both = np.zeros(12, np.int32), np.zeros((12, 8), np.int32), np.zeros((12, 8), np.int32)
            kernels.by_tile(x, count)
            kernels.running(x, inside)
            kernels.both_in_a_tile(x, both)
            np.testing.assert_array_equal(count, (x > 0).sum(1), device.target.arch)
            np.testing.assert_array_equal(inside, (x > 0).cumsum(1), device.target.arch)
            np.testing.assert_array_equal(both, (x > 0).astype(np.int32) + (x > 1), device.target.arch)
            lanes = device.target.warp_size
            for body in (kernels.by_block, kernels.by_warp)[: min(lanes, 2)]:
                total = np.zeros(1, np.int32)
                body(x.reshape(-1)[:lanes], total, launch=Blocks(1, threads=lanes))
                assert total[0] == (x.reshape(-1)[:lanes] > 0).sum(), (device.target.arch, body.name)
