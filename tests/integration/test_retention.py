"""A run of calls over several shapes, every tensor dropped, leaves a GPU holding no more after `krn.cache.clear()`
than it held after one warm call.

A cache that keeps a launch's buffers, an autoreleased object a thread never drains or a compiled graph no budget
bounds shows here as bytes the device still holds: on an M5 Ultra these kept 11 GB, 385 MB a call, 2.8 GB a shape and
64 MiB a kernel (2026-12-21). The CPU place is left out: its memory is the process's heap, whose allocator keeps what
a dropped tensor freed."""

import time
from collections.abc import Callable

import numpy as np
import pytest

import krn
from krn import Dispatch, Tensor, configure, la, nn
from krn.hw import DeviceKind
from krn.ops.candidates import LibraryTargetError
from krn.ops.convolution import Conv
from krn.runtime.host import Device

SHAPES = (8, 12, 16, 20, 24, 28)
SLACK = 32 << 20
DRIVER_SECONDS = 30

type Call = Callable[[Device, int, np.random.Generator], Tensor]


def convolution(*, transposed: bool) -> Call:
    def call(device: Device, batch: int, rng: np.random.Generator) -> Tensor:
        images = krn.tensor(rng.standard_normal((batch, 32, 96, 96), np.float32), device=device)
        weights = krn.tensor(rng.standard_normal((32, 32, 3, 3), np.float32), device=device)
        return Conv(transposed=transposed, padding=1)(images, weights)

    return call


def product(device: Device, batch: int, rng: np.random.Generator) -> Tensor:
    left = krn.tensor(rng.standard_normal((batch * 128, 1024), np.float32), device=device)
    right = krn.tensor(rng.standard_normal((1024, 2048), np.float32), device=device)
    return la.matmul(left, right)


def softmax(device: Device, batch: int, rng: np.random.Generator) -> Tensor:
    return nn.softmax(krn.tensor(rng.standard_normal((batch * 256, 4096), np.float32), device=device))


CALLS: dict[str, Call] = {
    "convolution": convolution(transposed=False),
    "transposed convolution": convolution(transposed=True),
    "product": product,
    "softmax": softmax,
}


def kept(call: Call, device: Device) -> int:
    """The bytes `device` holds past a clear after `call` over every shape.

    They are counted above what it held after one warm call, once the driver has had time to give freed memory back:
    Intel's keeps it for reuse and lets go of it 7 to 17 s later (2026-12-22)."""
    rng = np.random.default_rng(0)
    call(device, SHAPES[0], rng)
    krn.cache.clear()
    warm = device.resident_bytes()
    for batch in SHAPES:
        call(device, batch, rng)
    krn.cache.clear()
    given_back = time.monotonic() + DRIVER_SECONDS
    while (held := device.resident_bytes() - warm) > SLACK and time.monotonic() < given_back:
        time.sleep(0.5)
    return held


@pytest.mark.hardware
@pytest.mark.parametrize("mode", ["auto", "ours", "vendor"])
@pytest.mark.parametrize("name", CALLS)
def test_a_gpu_holds_no_more_after_a_clear_than_after_one_warm_call(name: str, mode: str) -> None:
    with configure(dispatch=Dispatch(mode=mode)):
        for device in (device for device in krn.devices() if device.kind is DeviceKind.GPU):
            try:
                held = kept(CALLS[name], device)
            except LibraryTargetError:
                assert mode == "vendor"
                continue
            assert held <= SLACK, f"{name} in {mode} mode left {held / 2**20:.0f} MiB on {device} past a clear"
