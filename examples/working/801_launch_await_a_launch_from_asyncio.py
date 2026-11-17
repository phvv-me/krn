"""Await a launch from asyncio: `await device.record()` suspends the task until the work queued on the device has run

A launch returns before the card has finished, so an asyncio program needs a point where it waits. `device.record()`
is that point as an awaitable, which lets other tasks run while the card works, and it raises any failure the launch
reported. The synchronous form is in 000. `krn.tensor(source, device=device)` copies an array to the card once,
and `tensor.numpy()` copies a result back. The sizes are checked against NumPy: one element, then 300, which leaves a
ragged last block.

Milestone: 7
Topics: asyncio, awaitable device, copies, ragged sizes
Needs: 000_baseline_hash_integers_on_a_device
"""

import asyncio
import logging

import numpy as np

import krn
from krn import Vector, items, kernel
from krn import types as T

log = logging.getLogger("801_launch_await_a_launch_from_asyncio")


@kernel
def add_two(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] + 2


async def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    for count in (1, 300):
        source = np.arange(count, dtype=np.float32)
        out = krn.empty(count, dtype=T.f32, device=device)
        add_two(krn.tensor(source, device=device), out)
        await device.record()
        np.testing.assert_array_equal(out.numpy(), source + 2)
        log.info("%s n=%d agrees with numpy", level, count)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    asyncio.run(main())
