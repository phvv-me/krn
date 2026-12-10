"""A failing kernel launched in a loop that never syncs through krn, as a leaderboard session's timed batches run
(kbench closes a krn batch with the context's synchronize alone): on every device krn lists, one launch that raises,
then 4,096 that pass, timed in windows of 512 and closed by kbench's synchronize, then krn's `device.sync`, which must
raise the first launch's ValueError once and pass when called again. Before `unwaited-settle.diff` a launch on CUDA
kept its error buffer until a krn sync and leased a new page-locked one each time, 14 us a launch on the GH200.

Run from a tree's root with `PYTHONPATH=tests/bench/harness/src:src:.`; exits 1 when a device does not deliver the
failure."""

import logging
import sys
import time
from collections.abc import Callable

import numpy as np

import krn
from krn import Items, T, Vector, grid, host, kernel
from krn.profile.bench.host import timer_of

log = logging.getLogger("unwaited")
LANES, WINDOW, WINDOWS = 300, 512, 8


@kernel
def fail_on_negative(x: Vector[T.f32], y: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        y[i] = 10.0
        if x[i] < 0.0:
            raise ValueError("negative input")
        y[i] = 20.0


def window(launch: Callable[[], None], barrier: Callable[[], None]) -> float:
    """The microseconds a launch of `WINDOW` back-to-back launches closed by `barrier`."""
    barrier()
    began = time.perf_counter()
    for _ in range(WINDOW):
        launch()
    barrier()
    return (time.perf_counter() - began) * 1e6 / WINDOW


def unwaited(device: host.Device, took: list[float]) -> None:
    """One raising launch and `WINDOWS` passing windows, then krn's sync.

    The windows' times are appended to `took`, so the caller has them when the sync raises."""
    wrong = np.ones(LANES, np.float32)
    wrong[1] = -2.0
    good, bad, y = krn.tensor(np.ones(LANES, np.float32)), krn.tensor(wrong), krn.zeros(LANES, dtype=T.f32)
    fail_on_negative(good, y, launch=Items(LANES))
    device.sync()
    fail_on_negative(bad, y, launch=Items(LANES))
    barrier = timer_of(device).synchronize
    took.extend(window(lambda: fail_on_negative(good, y, launch=Items(LANES)), barrier) for _ in range(WINDOWS))
    device.sync()


def delivered(device: host.Device) -> bool:
    """Whether the failing launch's ValueError arrives.

    It may arrive at a later launch or at the sync after the unwaited loop."""
    took: list[float] = []
    with device:
        try:
            unwaited(device, took)
        except ValueError as failure:
            log.info(
                "%s: %s after windows of %s us a launch", device.target.arch, failure, [round(us, 2) for us in took]
            )
            device.sync()
            return "negative input" in str(failure)
    log.info("%s: no failure delivered", device.target.arch)
    return False


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sys.exit(0 if all([delivered(device) for device in krn.devices()]) else 1)


if __name__ == "__main__":
    main()
