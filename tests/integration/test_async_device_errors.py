"""Device work awaited inside asyncio on every device `krn.devices()` lists: a device failure reaches the task group as
its own exception and cancels the sibling beside it. A cancelled wait for a stream is checked for the claim that it
returns only after the kernel has finished, which only an asynchronous device can show: on a synchronous device the
kernel finishes inside the launch call, so that case is a smoke test there and the Metal run is the one that counts."""

import asyncio

import numpy as np
import pytest

import krn
from krn import Items, T, Vector, grid, host, kernel
from krn.asyncio import drain

LANES = 300


@kernel
def fail_on_negative(x: Vector[T.f32], y: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        y[i] = 10.0
        if x[i] < 0.0:
            raise ValueError("negative input")
        y[i] = 20.0


async def _wait_in_a_group(stream: host.Stream) -> None:
    async with asyncio.TaskGroup() as group:
        group.create_task(drain([stream]))
        group.create_task(asyncio.sleep(60))


async def _cancel_a_started_wait(stream: host.Stream) -> None:
    waiter = asyncio.ensure_future(drain([stream]))
    await asyncio.sleep(0)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter


def _launch(device: host.Device, x: np.ndarray) -> tuple[host.Stream, krn.Tensor]:
    dx, y = krn.tensor(x, device=device), krn.zeros(LANES, dtype=T.f32, device=device)
    stream = device.stream()
    with stream:
        fail_on_negative(dx, y, launch=Items(LANES))
    return stream, y


def test_a_device_failure_reaches_the_task_group_and_cancels_its_sibling() -> None:
    x = np.ones(LANES, np.float32)
    x[1] = -2.0
    for device in krn.devices():
        stream, y = _launch(device, x)
        with pytest.raises(ExceptionGroup) as caught:
            asyncio.run(_wait_in_a_group(stream))
        assert caught.group_contains(ValueError, match="negative input")
        np.testing.assert_array_equal(y.numpy(), np.where(x < 0, 10.0, 20.0))


def test_cancelling_a_wait_for_a_stream_leaves_its_kernel_finished_and_its_output_complete() -> None:
    """Smoke test on a synchronous device; the ordering claim needs the asynchronous Metal run to mean anything."""
    x = np.ones(LANES, np.float32)
    for device in krn.devices():
        stream, y = _launch(device, x)
        asyncio.run(_cancel_a_started_wait(stream))
        assert not stream.pending_launches()
        np.testing.assert_array_equal(y.numpy(), np.full(LANES, 20.0, np.float32))
