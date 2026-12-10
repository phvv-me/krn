"""What the CPU's fan-out costs by a launch's chunks: an `items` loop over 2 to 128 chunks of 8,192 elements, timed
under the fan-out as built, under a team of all the host's cores whatever the chunks (`Whole`, Linux), and with every
chunk on the calling thread (`Serial`), and the widest and the narrowest launch alone and then in turn, with the host
threads born meanwhile (`/proc/self/task`): libgomp ends the pool threads a smaller team leaves out and starts them
again for the next larger one. `use` installs `Whole` or `Serial` for another tool (`profile_cell.py` under `FAN_OUT`).

Run from a tree's root with `PYTHONPATH=src:.`."""

import ctypes
import logging
import os
import statistics
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np
from krn.runtime.fan_out import ENTRY, FanOut, Teamed, fan_out

import krn
from krn import T, Vector, items, kernel
from krn.backends import _cpu
from krn.compiler.plan import CPU_WORKERS

log = logging.getLogger("teams")
CHUNK, LADDER = 1 << 13, (2, 4, 8, 16, 32, 128)
CALLS, BATCHES = 200, 7
TASKS = Path("/proc/self/task")


class Whole(Teamed):
    """A team of every core whatever the chunks; a member with no chunk left to claim returns at once."""

    def __call__(self, entry: int, frame: int, chunks: int) -> None:
        claims = (ctypes.c_uint64 * 4)(entry, frame, chunks, 0)
        self._parallel(self._team, ctypes.addressof(claims), CPU_WORKERS, 0)


class Serial(FanOut):
    """Every chunk on the calling thread, one after another: what the chunks cost with no fan-out."""

    def __call__(self, entry: int, frame: int, chunks: int) -> None:
        call = ENTRY(entry)
        for index in range(chunks):
            call(frame, index)


def use(way: str) -> None:
    """Replace the CPU's fan-out for this process: `whole` (Linux's team, of every core) or `serial`."""
    if way == "whole":
        fan_out().__class__ = Whole
    else:
        serial = Serial()
        _cpu.fan_out = lambda: serial


@kernel
def doubled(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x):
        out[i] = x[i] * 2.0


def each(call: Callable[[], None]) -> float:
    """The microseconds a call, the median of `BATCHES` batches of `CALLS` back-to-back calls."""
    took = []
    for _ in range(BATCHES):
        began = time.perf_counter()
        for _ in range(CALLS):
            call()
        took.append((time.perf_counter() - began) * 1e6 / CALLS)
    return statistics.median(took)


def tasks() -> set[str]:
    """The host threads of this process, empty where the system does not list them."""
    return set(os.listdir(TASKS)) if TASKS.is_dir() else set()


def turns(name: str, wide: Callable[[], None], narrow: Callable[[], None]) -> None:
    """Log the two launches alone and in turn under the fan-out in place, with the threads born in turn."""

    def pair() -> None:
        wide()
        narrow()

    pair()
    alone = each(wide), each(narrow)
    before = tasks()
    both = each(pair)
    born = len(tasks() - before)
    log.info("%s: wide %.1f us, narrow %.1f us, in turn %.1f us a pair, %d threads born", name, *alone, both, born)


def ladder(name: str, launches: dict[int, Callable[[], None]]) -> None:
    """Log a launch of each count of chunks under the fan-out in place."""
    for launch in launches.values():
        launch()
    log.info(
        "%s, us a launch by its chunks: %s", name, ", ".join(f"{n}: {each(run):.1f}" for n, run in launches.items())
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    device = next(each for each in krn.devices() if each.kind == "cpu")
    log.info("%s, %d cores, %s", device.target.arch, CPU_WORKERS, type(fan_out()).__name__)
    with device:
        held = {n: (krn.tensor(np.ones(n * CHUNK, np.float32)), krn.zeros(n * CHUNK, dtype=T.f32)) for n in LADDER}
        launches = {n: partial(doubled, x, out) for n, (x, out) in held.items()}
        ways = ("as built", *(("whole",) if isinstance(fan_out(), Teamed) else ()), "serial")
        for way in ways:
            if way in ("whole", "serial"):
                use(way)
            ladder(way, launches)
            if way != "serial":
                turns(way, launches[LADDER[-1]], launches[LADDER[0]])


if __name__ == "__main__":
    main()
