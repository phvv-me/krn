"""Time large `items` launches on the CPU by how the run of a thread is rounded.

The plan takes a run of `count // (threads * 4 * workers)` items, rounded down, so a launch has a few more blocks
than 4 a worker, and the launch then steps `ceil(blocks / (4 * workers))` blocks a chunk, rounded up: 2 blocks, so
about 2 chunks a worker where 4 were meant. Logs, for an argmax over a dimension (an item walks `side` elements),
a gather and a sum of two vectors, the blocks, the chunks and the time of a call under the plan's own run and under
runs rounded up so that the blocks are at most 4, 8 and 16 a worker. Run from a tree's root with
`PYTHONPATH=tests/bench/harness/src:src:.`; argv: the side of the argmax's cube, the items of the other two and the
calls a batch."""

import logging
import sys
import time
from collections.abc import Callable

import numpy as np

import krn
from krn import T, Vector, items, kernel
from krn.backends import _cpu
from krn.compiler import plan as planning
from krn.compiler.ir import Kernel
from krn.facts.targets import Target
from krn.frontend.geometry import Geometry
from krn.runtime.fan_out import FanOut, fan_out
from tests.bench.L1_reduction._krn import argument

log = logging.getLogger("run_rounding")
BATCHES = 7
REAL = fan_out()
PLAN = _cpu.plan
PER_WORKER = (4, 8, 16)


class Counted(FanOut):
    """The host's fan-out, keeping the chunks of the last launch it ran."""

    least = REAL.least
    chunks = 0

    def __call__(self, entry: int, frame: int, chunks: int) -> None:
        self.chunks = chunks
        REAL(entry, frame, chunks)


class Planned:
    """The CPU plan, keeping the threads, the run and the blocks of the last launch it planned."""

    threads = items = blocks = 0

    def __call__(self, kernel: Kernel, launch: Geometry, target: Target, *, walked: int = 1) -> planning.Plan:
        made = PLAN(kernel, launch, target, walked=walked)
        self.threads, self.items, self.blocks = made.threads, made.items, made.grid[0]
        return made


@kernel
def gathered(x: Vector[T.f32], at: Vector[T.i64], out: Vector[T.f32]) -> None:
    for i in items(out):
        out[i] = x[at[i]]


@kernel
def added(x: Vector[T.f32], y: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(out):
        out[i] = x[i] + y[i]


def timed(call: Callable[[], None], calls: int) -> float:
    """Microseconds a call, the least of `BATCHES` batches of `calls` calls."""
    best = float("inf")
    for _ in range(BATCHES):
        began = time.perf_counter_ns()
        for _ in range(calls):
            call()
        best = min(best, (time.perf_counter_ns() - began) / calls / 1e3)
    return best


def rounded(name: str, count: int, call: Callable[[], None], counted: Counted, planned: Planned, calls: int) -> None:
    """Log one kernel's blocks, chunks and time under the plan's run, then under each run rounded up."""
    call()
    threads = planned.threads
    runs = [None, *(-(-count // (threads * each * _cpu.CPU_WORKERS)) for each in PER_WORKER)]
    for run in runs:
        with krn.configure(**{"schedule.unroll": run}):
            call()
            took = timed(call, calls)
            log.info(
                "%s, %d threads a block, run %d (%s): %d blocks, %d chunks, %.1f us a call",
                name,
                threads,
                planned.items,
                "set" if run else "the plan's",
                planned.blocks,
                counted.chunks,
                took,
            )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    side, count, calls = (int(each) for each in sys.argv[1:4])
    counted, planned = Counted(), Planned()
    _cpu.fan_out, _cpu.plan = (lambda: counted), planned
    device = next(each for each in krn.devices() if each.kind == "cpu")
    rng = np.random.default_rng(0)
    cube = rng.standard_normal((side, side, side), np.float32)
    table, places = rng.standard_normal(count, np.float32), rng.integers(0, count, count)
    log.info("%s, %d workers", device.target.arch, _cpu.CPU_WORKERS)
    with device:
        x, best = krn.tensor(cube), krn.empty((side, side), dtype=T.i64)
        rounded(f"argmax at {side} cubed", side * side, lambda: argument(x, best, 1.0), counted, planned, calls)
        values, at, out = krn.tensor(table), krn.tensor(places), krn.empty(count, dtype=T.f32)
        rounded(f"gather of {count} items", count, lambda: gathered(values, at, out), counted, planned, calls)
        rounded(f"sum of two vectors of {count}", count, lambda: added(values, values, out), counted, planned, calls)


if __name__ == "__main__":
    main()
