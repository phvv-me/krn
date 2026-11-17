"""
A sliding window bounds the batches in flight, returns their results in order, and drain waits for every stream

Eight batches of a scaled copy run on their own streams, but only two are started and not yet yielded at any moment: the
window starts the next batch as soon as one finishes, so a slow batch never holds back the others. The results come out
in submission order, every output holds its doubled input, and the drain waits for the streams that ran them. The
public surface of krn.asyncio is exactly the four names it exports. Not shown: the Slots and Slot pool, which need a
second example of their own, and the timeout of drain, which needs a stream that stays busy.

Milestone: 8
Topics: asyncio window, depth, in-order results, drain, streams per batch, public surface
Needs: 800_launch_overlap_device_and_python_work
"""

import asyncio
import logging

import numpy as np

import krn
import krn.asyncio
from krn import Matrix, block, kernel
from krn import types as T

log = logging.getLogger("812_launch_window_bounds_the_batches_in_flight")

DEPTH = 2
BATCHES = 8


@kernel
def double(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(1, 16)
    out[rows, cols] = x[rows, cols] * 2.0


async def run_batch(device: krn.host.Device, x, out, streams: list, state: dict) -> None:
    state["started"] += 1
    state["peak"] = max(state["peak"], state["started"])
    async with device.stream() as stream:
        streams.append(stream)
        double[device](x, out)
    state["started"] -= 1


async def main(device: krn.host.Device) -> None:
    level = f"[device {device.target.arch}]"
    assert sorted(krn.asyncio.__all__) == ["Slot", "Slots", "drain", "window"], krn.asyncio.__all__
    rng = np.random.default_rng(0)
    inputs = [rng.standard_normal((4, 16)).astype(np.float32) for _ in range(BATCHES)]
    outputs = [krn.empty((4, 16), dtype=T.f32, device=device) for _ in range(BATCHES)]
    xs = [krn.tensor(array, device=device) for array in inputs]
    streams: list = []
    state = {"started": 0, "peak": 0}
    coroutines = (run_batch(device, x, out, streams, state) for x, out in zip(xs, outputs, strict=True))
    completed = 0
    async for _ in krn.asyncio.window(coroutines, depth=DEPTH):
        completed += 1
    await krn.asyncio.drain(streams)
    assert completed == BATCHES and state["peak"] <= DEPTH, (completed, state)
    for array, out in zip(inputs, outputs, strict=True):
        np.testing.assert_array_equal(out.numpy(), array * 2.0)
    log.info(
        "%s %d batches, at most %d in flight (peak %d), results in order and drained",
        level,
        completed,
        DEPTH,
        state["peak"],
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for device in krn.devices():
        asyncio.run(main(device))
