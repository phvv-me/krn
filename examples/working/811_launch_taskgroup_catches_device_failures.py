"""Device failures inside an asyncio TaskGroup reach `except*` by class, and the device keeps working

A batch runs its launch on its own stream, and a launch's failure is raised when the stream is awaited, inside the task
that awaits it. The TaskGroup gathers those failures, so one failing batch reaches `except*` as its leaf `ValueError`,
and two failing launches of one task reach it as a group of two. The TaskGroup cancels its other tasks when one fails,
so the example puts both failing launches in one task. A later batch on the same device still runs, and its output is
readable, so a failed launch does not stop the work after it.

Milestone: 1
Topics: asyncio TaskGroup, except* on device failures, failure totals, streams after a failure
Needs: 800_launch_overlap_device_and_python_work
"""

import asyncio
import logging

import numpy as np

import krn
from krn import host, items, kernel
from krn import types as T

log = logging.getLogger("811_launch_taskgroup_catches_device_failures")


@kernel
def double_positive(x: T.vf32, out: T.vf32) -> None:
    for i in items(out):
        if x[i] < 0.0:
            raise ValueError(f"negative input {x[i]:g}")
        out[i] = 2.0 * x[i]


async def batch(device: host.Device, x: krn.Tensor, out: krn.Tensor) -> None:
    with device:
        """One batch on its own stream: the launch fails when the stream is awaited at the end of the block."""
        async with device.stream():
            double_positive(x, out)


async def two_launches(device: host.Device, x: krn.Tensor, y: krn.Tensor) -> None:
    with device:
        """Two launches, both failing: the synchronize of the task raises their failures together. Both outputs are
        made first, since an upload may wait for the work before it, and a wait raises."""
        left, right = krn.zeros(2, dtype=T.f32), krn.zeros(2, dtype=T.f32)
        double_positive(x, left)
        double_positive(y, right)
        device.sync()


def leaves(group: BaseExceptionGroup) -> list[BaseException]:
    """The exceptions of a group, with every nested group replaced by its members."""
    found: list[BaseException] = []
    for error in group.exceptions:
        if isinstance(error, BaseExceptionGroup):
            found.extend(leaves(error))
        else:
            found.append(error)
    return found


async def run(device: host.Device) -> None:
    level = f"[device {device.target.arch}]"

    bad, out = krn.tensor(np.array([1, -2, 3], np.float32), device=device), krn.zeros(3, dtype=T.f32, device=device)
    caught: list[BaseException] = []
    try:
        async with asyncio.TaskGroup() as group:
            group.create_task(batch(device, bad, out))
    except* ValueError as errors:
        caught = list(errors.exceptions)
    assert [str(error) for error in caught] == ["negative input -2"], caught
    log.info("%s one failing batch: except* ValueError caught the leaf %r", level, str(caught[0]))

    first = krn.tensor(np.array([-1, 4], np.float32), device=device)
    second = krn.tensor(np.array([-3, 5], np.float32), device=device)
    total = 0
    try:
        async with asyncio.TaskGroup() as group:
            group.create_task(two_launches(device, first, second))
    except* ValueError as errors:
        total = len(leaves(errors))
    assert total == 2, total
    log.info("%s two failing launches: except* ValueError saw a group of %d", level, total)

    good = krn.tensor(np.array([1, 2, 3], np.float32), device=device)
    result = krn.zeros(3, dtype=T.f32, device=device)
    async with asyncio.timeout(30):
        await batch(device, good, result)
    np.testing.assert_array_equal(result.numpy(), np.array([2, 4, 6], np.float32))
    log.info("%s a later batch on the same device completed: %s", level, result.numpy().tolist())


async def main() -> None:
    for device in krn.devices():
        await run(device)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    asyncio.run(main())
