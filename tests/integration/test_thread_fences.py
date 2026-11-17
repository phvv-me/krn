"""Memory fences on every device `krn.devices()` lists: each fence name runs and orders a kernel's write before the
read that follows it, a target the catalog says lacks a fence refuses it by name, and a publisher and a reader of one
block hand a value across a device fence and a flag, with the reader's polls bounded so no run can hang.

A zero count of stale reads does not prove that the fences order anything: the hardware may order these accesses
without them. The message-passing check shows only that no run saw a flag without the value published before it."""

import re

import numpy as np
import pytest

import krn
from krn import Blocks, Items, Vector, atomic, block, items, kernel, thread
from krn import types as T
from krn.errors import TargetError
from krn.facts import catalog

PAYLOAD = 42
GROUP = 64


@kernel
def fence_block_copy(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] + 1
        thread.fence_block()


@kernel
def fence_device_copy(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] + 1
        thread.fence_device()


@kernel
def fence_system_copy(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] + 1
        thread.fence_system()


@kernel
def fence_acq_rel_block_copy(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] + 1
        thread.fence_acq_rel_block()


@kernel
def fence_acq_rel_device_copy(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] + 1
        thread.fence_acq_rel_device()


@kernel
def fence_acq_rel_system_copy(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x.shape[0]):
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
    if t == 32:  # a different warp or simdgroup of the block, so the reader polls while the publisher runs
        ready = atomic.or_(flag, pair, 0)
        polls = T.u32(0)
        while ready == 0 and polls < 4096:  # the bound: after 4096 polls the reader gives up, and sees no flag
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
            out = np.zeros_like(x)
            if catalog.BY_NAME[name].available_on(device.target):
                fenced[device](x, out, launch=Items(x.size))
                np.testing.assert_array_equal(out, x + 1, err_msg=f"{name} on {device.target.arch}")
            else:
                with pytest.raises(TargetError, match=re.escape(name)) as refused:
                    fenced[device](x, out, launch=Items(x.size))
                assert "Instead" in str(refused.value), str(refused.value)


def test_a_value_published_through_a_fence_and_a_flag_is_never_read_stale_on_every_device() -> None:
    """The reader sees the flag only after the publisher's fence and flag, and then reads the value after its own
    fence, so a run that sees the flag must see PAYLOAD. A run that never sees the flag gives up after 4096 polls. The
    test asserts that the runs which saw the flag all read PAYLOAD, and that some did see it."""
    pairs = 512
    for device in krn.devices():
        payload = np.zeros(pairs, np.uint32)
        flag = np.zeros(pairs, np.uint32)
        out = np.zeros(pairs, np.uint32)
        seen = np.zeros(pairs, np.uint32)
        publish_and_read[device](PAYLOAD, payload, flag, out, seen, launch=Blocks(pairs, threads=GROUP))
        stale = np.flatnonzero((seen == 1) & (out != PAYLOAD))
        assert stale.size == 0, (device.target.arch, stale[:5].tolist(), out[stale[:5]].tolist())
        assert seen.any(), f"no reader saw its flag on {device.target.arch}, so the check read nothing"
