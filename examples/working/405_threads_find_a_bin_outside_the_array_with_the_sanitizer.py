"""Find a bin outside the array with the sanitizer: a histogram update past the end runs, and the sanitizer names it

The device does not check indices (roadmap/01-language/math-semantics.md rule 13), so a launch that adds to bin 4 of a
4-bin histogram returns with no error. Bin 0 is counted in the array, and the update of bin 4 is written past its end,
to memory the array does not own, so the array reads `[1, 0, 0, 0]` and shows nothing of the lost update. The same
launch under the sanitizer reports it: compute-sanitizer's memcheck on NVIDIA. On an Apple GPU Metal's shader
validation layer reports invalid stores and loads but not device atomics (probed on the Apple M4 Pro: the atomic
update reports 0 errors, the plain store of the same index reports 1), so there the bin is found through its plain
store, and the atomic count is logged. The guarded forms, `if values[i] < bins.shape[0]`, report none. Each launch runs
as a child process under the tool, with a timeout, and the report is read back and counted.

Milestone: 4
Topics: atomics, histograms, bounds, sanitizers
Needs: 400_threads_update_memory_with_atomics
"""

import logging
import sys
from pathlib import Path

import numpy as np

import krn
from krn import Items, Vector, atomic, grid, host, kernel
from krn import types as T
from krn.debug import ComputeSanitizer, Sanitizer, SanitizerTool, ShaderValidation

log = logging.getLogger("405_threads_find_a_bin_outside_the_array_with_the_sanitizer")
BINS, OUTSIDE = 4, 4


@kernel
def histogram(values: Vector[T.i32], bins: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    if i < values.shape[0]:
        atomic.add(bins, values[i], 1)


@kernel
def histogram_guarded(values: Vector[T.i32], bins: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    if i < values.shape[0] and values[i] < bins.shape[0]:
        atomic.add(bins, values[i], 1)


@kernel
def store_bin(values: Vector[T.i32], bins: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    if i < values.shape[0]:
        bins[values[i]] = 1


@kernel
def store_bin_guarded(values: Vector[T.i32], bins: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    if i < values.shape[0] and values[i] < bins.shape[0]:
        bins[values[i]] = 1


KERNELS = {
    "histogram": histogram,
    "histogram_guarded": histogram_guarded,
    "store_bin": store_bin,
    "store_bin_guarded": store_bin_guarded,
}


def child(name: str, outside: int) -> None:
    """Run the named kernel on the values 0 and `outside`, as one launch under the sanitizer."""
    device = krn.device()
    values = krn.tensor(np.array([0, outside], np.int32), device=device)
    bins = krn.tensor(np.zeros(BINS, np.int32), device=device)
    KERNELS[name](values, bins, launch=Items(2))
    device.sync()


def checked_by_the_cpu(device: host.Device, level: str) -> None:
    """A CPU checks each index itself, so the update past the end is refused by name at the launch, and nothing is
    written past the end. No external sanitizer runs on it, and the guarded form still counts every update."""
    values = krn.tensor(np.array([0, OUTSIDE], np.int32), device=device)
    bins = krn.tensor(np.zeros(BINS, np.int32), device=device)
    try:
        histogram(values, bins, launch=Items(2))
        device.sync()
    except IndexError as error:
        assert f"index {OUTSIDE} is out of bounds for axis 0 of `bins` with extent {BINS}" in str(error), str(error)
        log.info("%s the update of bin %d is refused by name at the launch: %s", level, OUTSIDE, error)
    else:
        raise AssertionError("the CPU wrote past the end of bins")
    guarded = krn.tensor(np.zeros(BINS, np.int32), device=device)
    histogram_guarded(values, guarded, launch=Items(2))
    device.sync()
    assert guarded.numpy().tolist() == [1, 0, 0, 0], guarded.numpy().tolist()
    log.info("%s the guarded form counts bin 0 and skips bin %d: %s", level, OUTSIDE, guarded.numpy().tolist())


def main() -> None:
    if sys.argv[1:2] == ["--child"]:
        child(sys.argv[2], int(sys.argv[3]))
        return
    device = krn.device()
    level = f"[device {device.target.arch}]"
    if device.target.vendor == "cpu":
        checked_by_the_cpu(device, level)
        return
    apple = device.target.vendor == "apple"
    tool: SanitizerTool = ShaderValidation() if apple else ComputeSanitizer(Sanitizer.MEMCHECK)

    values = krn.tensor(np.array([0, OUTSIDE], np.int32), device=device)
    bins = krn.tensor(np.zeros(BINS, np.int32), device=device)
    histogram(values, bins, launch=Items(2))
    device.sync()
    assert bins.numpy().tolist() == [1, 0, 0, 0], bins.numpy().tolist()
    log.info(
        "%s unchecked: the array reads %s; the update of bin %d went past its end",
        level,
        bins.numpy().tolist(),
        OUTSIDE,
    )

    bad, good = ("store_bin", "store_bin_guarded") if apple else ("histogram", "histogram_guarded")
    found = tool.run(Path(__file__), "--child", bad, str(OUTSIDE))
    assert found.errors >= 1, found.text
    log.info("%s sanitizer on the out-of-range bin: %d report(s), child exit %d", level, found.errors, found.exit_code)
    if apple:
        atomic_run = tool.run(Path(__file__), "--child", "histogram", str(OUTSIDE))
        log.info("%s shader validation does not check the atomic update: %d report(s) for it", level, atomic_run.errors)

    clean = tool.run(Path(__file__), "--child", good, str(OUTSIDE))
    assert clean.errors == 0, clean.text
    log.info("%s sanitizer on the guarded bin: %d reports, the guard skips bin %d", level, clean.errors, OUTSIDE)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
