import re

import numpy as np
import pytest

import krn
from krn import Blocks, Items, Vector, atomic, block, catalog, items, kernel, thread
from krn import types as T
from krn.errors import TargetError

PAYLOAD = 42
GROUP = 64


@kernel
def fence_block_copy(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x):
        out[i] = x[i] + 1
        thread.fence_block()


@kernel
def fence_device_copy(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x):
        out[i] = x[i] + 1
        thread.fence_device()


@kernel
def fence_system_copy(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x):
        out[i] = x[i] + 1
        thread.fence_system()


@kernel
def fence_acq_rel_block_copy(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x):
        out[i] = x[i] + 1
        thread.fence_acq_rel_block()


@kernel
def fence_acq_rel_device_copy(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x):
        out[i] = x[i] + 1
        thread.fence_acq_rel_device()


@kernel
def fence_acq_rel_system_copy(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x):
        out[i] = x[i] + 1
        thread.fence_acq_rel_system()


@kernel
def publish_and_read(
    value: T.u32, payload: Vector[T.u32], flag: Vector[T.u32], out: Vector[T.u32], seen: Vector[T.u32]
) -> None:
    pair = block.index().x
    t = thread.index().x
    if t == 0:
        payload[pair] = value
        thread.fence_device()
        atomic.exch(flag, pair, 1)
    if t == 32:
        ready = atomic.or_(flag, pair, 0)
        polls = T.u32(0)
        while ready == 0 and polls < 4096:
            ready = atomic.or_(flag, pair, 0)
            polls += 1
        if ready != 0:
            thread.fence_device()
            out[pair] = payload[pair]
            seen[pair] = 1


FENCE_KERNELS = (
    ("thread.fence_block", fence_block_copy),
    ("thread.fence_device", fence_device_copy),
    ("thread.fence_system", fence_system_copy),
    ("thread.fence_acq_rel_block", fence_acq_rel_block_copy),
    ("thread.fence_acq_rel_device", fence_acq_rel_device_copy),
    ("thread.fence_acq_rel_system", fence_acq_rel_system_copy),
)


def test_each_fence_runs_and_orders_the_write_before_it_on_every_device() -> None:
    x = np.arange(256, dtype=np.uint32)
    for name, fenced in FENCE_KERNELS:
        for device in krn.devices():
            with device:
                out = np.zeros_like(x)
                if catalog.BY_NAME[name].available_on(device.target):
                    fenced(x, out, launch=Items(x.size))
                    np.testing.assert_array_equal(out, x + 1, err_msg=f"{name} on {device.target.arch}")
                else:
                    with pytest.raises(TargetError, match=re.escape(name)) as refused:
                        fenced(x, out, launch=Items(x.size))
                    assert "Instead" in str(refused.value), str(refused.value)


def test_a_value_published_through_a_fence_and_a_flag_is_never_read_stale_on_every_device() -> None:
    """The reader sees the flag only after the publisher's fence and flag, and then reads the value after its own fence,
    so a run that sees the flag must see PAYLOAD. A run that never sees the flag gives up after 4096 polls."""
    pairs = 512
    for device in krn.devices():
        with device:
            payload = np.zeros(pairs, np.uint32)
            flag = np.zeros(pairs, np.uint32)
            out = np.zeros(pairs, np.uint32)
            seen = np.zeros(pairs, np.uint32)
            publish_and_read(PAYLOAD, payload, flag, out, seen, launch=Blocks(pairs, threads=GROUP))
            stale = np.flatnonzero((seen == 1) & (out != PAYLOAD))
            assert stale.size == 0, (device.target.arch, stale[:5].tolist(), out[stale[:5]].tolist())
            assert seen.any(), f"no reader saw its flag on {device.target.arch}, so the check read nothing"
