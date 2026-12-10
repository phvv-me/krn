"""What a launch pays on the host because its kernel can fail: the same kernel with and without a `raise` that never
fires, launched hot at one element on every device krn lists, in batches closed by krn's `device.sync` (the median of
9 batches of 2,048 calls), then the host functions the failing kernel's launches spend the most in.

Run from a tree's root with `PYTHONPATH=src:.`."""

import cProfile
import io
import logging
import pstats
import statistics
import time
from collections.abc import Callable
from functools import partial

import numpy as np

import krn
from krn import T, Vector, host, items, kernel

log = logging.getLogger("failing")
CALLS, BATCHES, TRACED = 2048, 9, 20


@kernel
def halved(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x):
        out[i] = x[i] * 0.5


@kernel
def halved_or_raised(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x):
        if x[i] < 0.0:
            raise ValueError("negative input")
        out[i] = x[i] * 0.5


def batch(call: Callable[[], None], device: host.Device) -> float:
    """The microseconds a call of `CALLS` back-to-back calls closed by the device's sync."""
    device.sync()
    began = time.perf_counter()
    for _ in range(CALLS):
        call()
    device.sync()
    return (time.perf_counter() - began) * 1e6 / CALLS


def traced(call: Callable[[], None], device: host.Device) -> str:
    """The host functions of `TRACED` batches, by their own time."""
    trace = cProfile.Profile()
    trace.enable()
    for _ in range(TRACED):
        batch(call, device)
    trace.disable()
    text = io.StringIO()
    pstats.Stats(trace, stream=text).sort_stats("tottime").print_stats(28)
    return text.getvalue()


def measured(device: host.Device) -> None:
    """Log the two kernels' times on `device`, then the failing kernel's host functions."""
    x, out = krn.tensor(np.ones(1, np.float32)), krn.zeros(1, dtype=T.f32)
    calls = {"plain": partial(halved, x, out), "failing": partial(halved_or_raised, x, out)}
    for call in calls.values():
        batch(call, device)
    took = {name: statistics.median(batch(call, device) for _ in range(BATCHES)) for name, call in calls.items()}
    log.info("%s: %s us a call", device.target.arch, ", ".join(f"{name} {us:.2f}" for name, us in took.items()))
    log.info("%s, the failing kernel's launches:\n%s", device.target.arch, traced(calls["failing"], device))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for device in krn.devices():
        with device:
            measured(device)


if __name__ == "__main__":
    main()
