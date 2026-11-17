"""Where the time of one call goes: its wait, its device time, and what an idle device costs it

A timing of a short kernel is not one number. The device runs the same launch slower after it has rested, so
`latency` times the call twice: back to back (`hot`) and after an idle gap (`cold`), and `idle_penalty` is the cold
median over the hot one. A profiled session then splits each launch: `wait_ns` is the time between the launch's submit
and its first instruction on the device, `duration_ns` is its time on the device, `threads` is every thread it started
and `static_shared_mem` the shared memory a block reserves. The elements over the threads say how many elements one
thread walks in turn, the serial part of the launch. `Profile.efficiency()` gathers the calls of one kernel, and
its `best_ms` is the shortest of them: a total far above calls times best says the same launch ran slow at times, which
on a GPU is a device that clocked down while it was idle. A device whose tracer records no kernel says so through
`activity_gap`, and the example then reports the host times alone. The times describe this machine and this run, so
they are logged as observations; the result of every call is checked against NumPy.

Milestone: 7
Topics: profiler, launch wait, device time, idle penalty, benchmark samples
Needs: 820_launch_read_profiler_notices_and_device_readings
"""

import logging
import time
from collections.abc import Callable, Sequence

import numpy as np

import krn
from krn import Vector, items, kernel
from krn import types as T
from krn.profile import KernelTrace, Latency, Profile, Profiler, latency

MS = 1e3
SIZE, CALLS, GAP = 1 << 20, 6, 0.02
log = logging.getLogger("840_launch_split_a_call_into_wait_and_device_time")


@kernel
def scale(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = 2 * x[i]


def _hot_and_cold(call: Callable[[], None], sync: Callable[[], None]) -> Latency:
    """One call timed back to back and after an idle gap."""
    timed = latency(call, sync=sync, gap=GAP, iters=CALLS)
    assert len(timed.hot.samples) == len(timed.cold.samples) == CALLS
    return timed


def _profiled(call: Callable[[], None], sync: Callable[[], None]) -> tuple[Profile, str]:
    """The profile of `CALLS` launches, each after an idle gap, and why it may hold no kernel record."""
    with Profiler() as profiler:
        for _ in range(CALLS):
            time.sleep(GAP)
            call()
            sync()
    return profiler.result(), profiler.activity_gap or "its tracer names none"


def _report(level: str, profile: Profile, kernels: Sequence[KernelTrace]) -> None:
    """Check the records of the launches and log the split of their time."""
    assert len(kernels) == CALLS
    for record in kernels:
        assert record.duration_ns > 0
        assert record.threads > 0  # a launch may start fewer threads than elements: each then walks several
        assert record.wait_ns is None or record.wait_ns >= 0
    (row,) = [row for row in profile.efficiency().rows if row.name == kernels[0].name]
    assert row.calls == CALLS
    assert row.best_ms * CALLS <= row.total_ms + 1e-9
    threads = kernels[0].threads
    log.info(
        "%s %d launches of `%s`: %d threads each, %.1f elements per thread",
        level,
        row.calls,
        row.name,
        threads,
        SIZE / threads,
    )
    wait = "not read by this tracer" if row.wait_ms is None else f"{row.wait_ms:.3f} ms (median)"
    log.info(
        "%s device time: best %.3f ms, mean %.3f ms; wait between submit and start: %s",
        level,
        row.best_ms,
        row.total_ms / row.calls,
        wait,
    )
    log.info("%s a block reserves %d bytes of shared memory", level, row.shared_bytes)


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    source = np.arange(SIZE, dtype=np.float32)
    x, out = krn.tensor(source, device=device), krn.empty(SIZE, dtype=T.f32, device=device)
    launch = device.launcher(scale)

    def call() -> None:
        launch(x, out)

    call()  # the first call compiles, outside every timing
    device.sync()
    timed = _hot_and_cold(call, device.sync)
    np.testing.assert_array_equal(out.numpy(), 2 * source)
    log.info(
        "%s one call takes %.0f us back to back and %.0f us after %.0f ms of idle",
        level,
        timed.hot.median_us,
        timed.cold.median_us,
        GAP * MS,
    )
    log.info("%s idle penalty %.2f", level, timed.idle_penalty)
    profile, gap = _profiled(call, device.sync)
    kernels = [record for record in profile.kernels if not record.internal]
    if kernels:
        _report(level, profile, kernels)
    else:
        log.info("%s no kernel records on this device: %s", level, gap)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
