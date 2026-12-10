import numpy as np
import pytest

import krn
from krn import Blocks, Vector, block, grid, kernel
from krn import types as T
from krn.errors import PlacementError, TargetError

from .test_refusal_set import copy_f32

BLOCK = 2048


@kernel
def threads_seen(out: Vector[T.u32]) -> None:
    i = grid.thread_rank()
    if i < out.shape[0]:
        out[i] = block.num_threads()


def test_arguments_on_two_devices_are_a_placement_error_naming_the_remedy() -> None:
    devices = list(krn.devices())
    if len(devices) < 2:
        pytest.skip("the mixed-device row needs two devices; this machine lists one")
    first, second = devices[0], devices[1]
    x = krn.tensor(np.ones(32, np.float32), device=first)
    out = krn.empty(32, dtype=T.f32, device=second)
    with pytest.raises(PlacementError, match="copy the arguments to one device"):
        copy_f32(x, out, launch=Blocks(1, threads=32))


def test_a_block_of_2048_threads_is_refused_where_the_device_limits_it_and_runs_every_thread_elsewhere() -> None:
    for device in krn.devices():
        with device:
            out = np.zeros(BLOCK, np.uint32)
            limit = device.adapter.limits.max_threads_per_block
            if limit is not None and limit < BLOCK:
                with pytest.raises(TargetError) as refused:
                    threads_seen(out, launch=Blocks(1, threads=BLOCK))
                assert f"{limit} threads per block" in str(refused.value), (device, str(refused.value))
                assert "Instead:" in str(refused.value), (device, str(refused.value))
                continue
            threads_seen(out, launch=Blocks(1, threads=BLOCK))
            np.testing.assert_array_equal(out, np.full(BLOCK, BLOCK), err_msg=f"every thread ran on {device}")


def test_a_device_first_factory_call_is_refused_on_the_host_and_names_the_host_form_on_every_device() -> None:
    for device in krn.devices():
        with pytest.raises(TypeError, match=r"on the host, call `krn\.empty\(shape") as refused:
            krn.empty(T.f32, 3, device=device)
        assert "krn.empty(shape, dtype=..., device=...)" in str(refused.value), (device, str(refused.value))
        assert krn.empty((2, 3), dtype=T.f32, device=device).shape == (2, 3), device
