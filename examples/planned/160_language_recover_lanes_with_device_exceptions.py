"""Exceptions in kernels: handlers recover lanes, uncaught errors reach the host, and `finally` runs on every lane

A `try` in a kernel is lane-local: the lane that raises runs its own handler while the other lanes continue, and a
`finally` block runs once for every lane, whether its body completed, was caught or failed. An error no handler
matches fails the launch when it is synchronized, and the writes the other lanes made stay in the output. A launch
with several such errors arrives together as a `KernelErrorGroup`, each member with its own payload and the notes the
device recorded: the block and thread that failed and the line that raised. A handler names the exception classes it
catches. `device.sync()` is where the host learns of the failed launches, and the syncs in this example show that
timing.

Milestone: 1
Topics: exceptions, handlers, lane-local recovery, error groups, finally
Needs: 100_language_write_saxpy_in_the_simt_style
"""

import logging

import numpy as np

import krn
from krn import Items, grid, kernel
from krn import types as T
from krn.errors import KernelErrorGroup

log = logging.getLogger("160_language_recover_lanes_with_device_exceptions")
LANES = 300


@kernel
def recover(x: T.vf32, y: T.vf32) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            if x[i] == 0.0:
                raise ValueError("zero input")
            y[i] = 1.0 / x[i]
        except ValueError:
            y[i] = -1.0


@kernel
def recover_counted(x: T.vf32, y: T.vf32, count: T.vi32) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            if x[i] == 0.0:
                raise ValueError("zero input")
            y[i] = 1.0 / x[i]
        except ValueError:
            y[i] = -1.0
        finally:
            count[i] = count[i] + 1


@kernel
def uncaught(x: T.vf32, y: T.vf32) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        y[i] = 10.0
        if x[i] < 0.0:
            raise ValueError("negative input")
        y[i] = 20.0


@kernel
def negatives(x: T.vf32, y: T.vf32) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        y[i] = 10.0
        if x[i] < 0.0:
            raise ValueError(f"negative input {x[i]:g}")
        y[i] = 20.0


@kernel
def cleanup(x: T.vf32, count: T.vi32) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            if x[i] == 0.0:
                raise ValueError("zero input")
        finally:
            count[i] = count[i] + 1


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"

    x_host = np.tile(np.array([2.0, 0.0, 4.0, 8.0], np.float32), LANES // 4)  # every fourth lane fails and recovers
    y = krn.zeros(LANES, dtype=T.f32, device=device)
    recover(krn.tensor(x_host, device=device), y, launch=Items(LANES))
    np.testing.assert_array_equal(y.numpy(), np.tile([0.5, -1.0, 0.25, 0.125], LANES // 4))
    log.info("%s recover: the handler recovered %d lanes", level, int(np.count_nonzero(x_host == 0)))

    count = krn.zeros(LANES, dtype=T.i32, device=device)
    zeros = krn.zeros(LANES, dtype=T.f32, device=device)
    recover_counted(krn.tensor(x_host, device=device), zeros, count, launch=Items(LANES))
    np.testing.assert_array_equal(count.numpy(), np.ones(LANES, np.int32))  # the caught lanes ran finally too
    log.info("%s recover_counted: finally ran once on every lane, caught or not", level)

    x_bad = np.ones(LANES, np.float32)
    x_bad[1] = -2.0  # lane 1 has no handler
    negative, y = krn.tensor(x_bad, device=device), krn.zeros(LANES, dtype=T.f32, device=device)
    try:
        uncaught(negative, y, launch=Items(LANES))
        device.sync()
    except ValueError as error:
        assert str(error) == "negative input"  # one actual failure is delivered bare
    else:
        raise AssertionError("the uncaught error was not delivered")
    np.testing.assert_array_equal(y.numpy(), np.where(x_bad < 0, 10.0, 20.0))  # the other lanes kept their writes
    log.info("%s uncaught delivered bare; the other %d lanes kept their writes", level, LANES - 1)

    x_grouped = np.ones(LANES, np.float32)
    x_grouped[[1, 3]] = [-2.0, -3.0]  # lanes 1 and 3 fail, each with a payload
    grouped, y = krn.tensor(x_grouped, device=device), krn.zeros(LANES, dtype=T.f32, device=device)
    try:
        negatives(grouped, y, launch=Items(LANES))
        device.sync()
    except KernelErrorGroup as group:
        assert group.total_observed == 2
        members = sorted(group.exceptions, key=str)
    else:
        raise AssertionError("the grouped errors were not delivered")
    assert [str(member) for member in members] == ["negative input -2", "negative input -3"]
    lane_of = {"negative input -2": 1, "negative input -3": 3}
    for member in members:
        assert f"block 0, thread {lane_of[str(member)]}" in member.__notes__, member.__notes__
        for note in member.__notes__:
            log.info("%s device record: %s", level, note)
    np.testing.assert_array_equal(y.numpy(), np.where(x_grouped < 0, 10.0, 20.0))  # each failing lane kept its write

    x_one = np.ones(LANES, np.float32)
    x_one[1] = 0.0
    count = krn.zeros(LANES, dtype=T.i32, device=device)
    try:
        cleanup(krn.tensor(x_one, device=device), count, launch=Items(LANES))
        device.sync()
    except ValueError as error:
        assert str(error) == "zero input"
    else:
        raise AssertionError("the uncaught error was not delivered")
    np.testing.assert_array_equal(count.numpy(), np.ones(LANES, np.int32))  # finally ran once on every lane
    log.info("%s finally ran once per lane with an uncaught error; count is 1 everywhere", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
