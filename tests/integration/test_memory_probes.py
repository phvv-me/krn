"""Each allocation class of every device `krn.devices()` lists is probed. Device memory takes a host write, a device
read and write, an explicit sync and a host read, and must return the host's values; a class the device does not
confirm is refused before any round trip, with the way out named. No class may fault, return wrong values, or be
admitted by the access without a round trip to test it."""

from functools import partial

import numpy as np
import pytest

import krn
from krn import Items, T, Vector, items, kernel
from krn._devices.memory_probe import Outcome, probe_allocations
from krn.hw.devices.base import Allocation

N = 257


@kernel
def copy_each(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i]


def device_round_trip(device: krn.host.Device) -> None:
    host = np.arange(N, dtype=np.uint32) * np.uint32(7) + np.uint32(3)
    dx = krn.tensor(host, device=device)
    out = krn.zeros(N, dtype=T.u32, device=device)
    copy_each(dx, out, launch=Items(N))
    device.sync()
    np.testing.assert_array_equal(out.numpy(), host)


@pytest.mark.hardware
def test_each_allocation_class_is_admitted_or_refused_with_its_way_out_on_every_device() -> None:
    for device in krn.devices():
        records = probe_allocations(
            device.adapter.access, device.token, {Allocation.DEVICE: partial(device_round_trip, device)}
        )
        by_class = {record.allocation: record for record in records}
        assert by_class[Allocation.DEVICE].outcome is Outcome.ADMITTED, by_class[Allocation.DEVICE].detail
        for allocation in (Allocation.MANAGED, Allocation.SYSTEM):
            record = by_class[allocation]
            assert record.outcome is Outcome.UNPROBED, (allocation, record.outcome, record.detail)
            assert "Instead:" in record.detail, record.detail
