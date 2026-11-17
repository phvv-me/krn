"""A strided upload owns its copy: the host array may be deleted while the launch is still queued

`krn.tensor` of a strided view copies the view's elements to the card, so the source array can be deleted
before the device finishes. The example uploads every second element of a 600-element array, deletes the source,
awaits the device, and compares the 300 results with the strided input plus 2 bit for bit, on every device. The
expected values are taken before the delete, so the comparison never reads the freed array. Not shown: a copy between
two streams, which this example does not reach.

Milestone: 8
Topics: uploads, strided views, host array lifetime, asyncio, awaitable device
Needs: 801_launch_await_a_launch_from_asyncio
"""

import asyncio
import logging

import numpy as np

import krn
from krn import Vector, items, kernel
from krn import types as T

log = logging.getLogger("838_launch_upload_a_strided_view_then_drop_it")


@kernel
def add_two(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] + 2


async def main() -> None:
    for device in krn.devices():
        level = f"[device {device.target.arch}]"
        source = np.arange(600, dtype=np.float32)
        expected = source[::2] + 2
        x = krn.tensor(source[::2], device=device, copy=True)
        out = krn.empty((300,), dtype=T.f32, device=device)
        add_two[device](x, out)
        del source
        await device.record()
        np.testing.assert_array_equal(out.numpy(), expected)
        log.info("%s the strided upload agrees with the strided input plus 2 after its source was dropped", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    asyncio.run(main())
