"""A raise that can end some lanes of a block before a barrier is refused, a raise on a uniform value is admitted, and a
checked failure before a barrier leaves the other lanes running

A barrier waits for every lane of its block, so a raise that a lane takes alone would leave the others waiting forever.
The compiler refuses a raise that depends on a thread's own value and comes before a barrier, and names both lines. A
raise on a value every lane shares, such as a parameter, is admitted before the same barrier. A checked operation that
fails in one lane before a barrier is not a raise the user wrote: that lane records its error and keeps reaching the
barrier with its state marked failed, so its later writes are dropped while the other lanes finish with their values.

Milestone: 1
Topics: raise before a barrier, uniform raises, checked failures before a barrier, failed lanes keep reaching barriers
Needs: 166_language_refused_handlers_and_barriers
"""

import logging
from functools import partial
from pathlib import Path

import numpy as np

import krn
from krn import Items, block, grid, kernel
from krn import types as T
from krn.errors import CaptureError

log = logging.getLogger("116_language_raise_before_a_barrier_is_refused")

LANES = 4


@kernel
def nested_raise_before_barrier(x: T.vf32, out: T.vf32) -> None:
    i = grid.thread_rank()
    if i < x.shape[0] and x[i] > 2.0:
        raise ValueError("too large")  # the raise that can end one lane
    block.sync()  # the barrier the other lanes wait at
    out[i] = x[i] + 1.0


@kernel
def uniform_raise_before_barrier(x: T.vf32, out: T.vf32, n: T.u32) -> None:
    if n == 0:
        raise ValueError("no work")
    block.sync()
    i = grid.thread_rank()
    if i < x.shape[0]:
        out[i] = x[i] + 1.0


@kernel
def divide_then_sync(x: T.vi32, d: T.vi32, out: T.vi32) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        out[i] = x[i] // d[i]  # lane 1 overflows here and fails, its later writes are dropped
    block.sync()
    if i < x.shape[0]:
        out[i] = out[i] + 1


def line_of(marker: str) -> int:
    """The 1-based line of this file that holds `marker`."""
    return next(n for n, text in enumerate(Path(__file__).read_text().splitlines(), 1) if marker in text)


def refused(launch: partial, *fragments: str) -> None:
    """The launch must raise a CaptureError whose message holds every fragment; capture runs before any device write."""
    try:
        launch()
    except CaptureError as error:
        for fragment in fragments:
            assert fragment in str(error), str(error)
    else:
        raise AssertionError("expected a CaptureError")


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    name = Path(__file__).name
    level = f"[device {device.target.arch}]"
    x = krn.tensor(np.array([1, 3, 2, 0], np.float32), device=device)
    out = krn.zeros(LANES, dtype=T.f32, device=device)
    raise_line = line_of("the raise that can end one lane")
    barrier_line = line_of("the barrier the other lanes wait at")
    refused(
        partial(nested_raise_before_barrier[device], x, out, launch=Items(LANES)),
        "this raise can end some lanes of a block while the others wait at the barrier at",
        f"{name}:{raise_line}:",
        f"barrier at {Path(__file__)}:{barrier_line}:",
    )
    assert not out.numpy().any(), out.numpy()
    log.info("%s the raise on line %d is refused; it names the barrier on line %d", level, raise_line, barrier_line)

    out = krn.zeros(LANES, dtype=T.f32, device=device)
    uniform_raise_before_barrier[device](x, out, 1, launch=Items(LANES))
    device.sync()
    np.testing.assert_array_equal(out.numpy(), np.array([2, 4, 3, 1], np.float32))
    log.info("%s a raise on a parameter is admitted before the barrier: %s", level, out.numpy().tolist())

    x = krn.tensor(np.array([10, -2147483648, 9, 8], np.int32), device=device)
    d = krn.tensor(np.array([2, -1, 3, 4], np.int32), device=device)
    out = krn.zeros(LANES, dtype=T.i32, device=device)
    try:
        divide_then_sync[device](x, d, out, launch=Items(LANES))
        device.sync()
    except OverflowError as error:
        assert "i32 division overflows" in str(error), str(error)
    else:
        raise AssertionError("the overflowing lane was honored")
    np.testing.assert_array_equal(out.numpy(), np.array([6, 0, 4, 3], np.int32))
    log.info("%s the failed lane keeps its state and reaches the barrier: outputs %s", level, out.numpy().tolist())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
