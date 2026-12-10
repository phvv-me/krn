"""Time kernels that can fail on the CPU by the shape of their blocks: a heavy item and a light one.

A kernel that can fail keeps blocks of `schedule.element_threads` threads on a CPU (256 unless set), each thread a
run of at most `schedule.unroll` items (16 unless set), so a block is 4,096 items and a chunk no smaller. The heavy
item is the argmax over a dimension (an item walks `side` elements), the light one a gather (an item reads one
element at an index, which the bound check can refuse). Logs, for each pair of settings, the chunks the fan-out is
asked for and the time of a call, the least of several batches. Run from a tree's root with
`PYTHONPATH=tests/bench/harness/src:src:.`; argv: the side of the argmax's cube (100), the gather's items (1000000)
and the calls a batch (100)."""

import logging
import sys
import time
from collections.abc import Callable

import numpy as np

import krn
from krn import T, Vector, items, kernel
from krn.backends import _cpu
from krn.runtime.fan_out import FanOut, fan_out
from tests.bench.L1_reduction._krn import argument

log = logging.getLogger("fail_blocks")
BATCHES = 7
REAL = fan_out()
SHAPES = ((None, None), (64, None), (16, None), (4, None), (1, None), (1, 16), (1, 64), (1, 256))


class Counted(FanOut):
    """The host's fan-out, keeping the chunks of the last launch it ran."""

    least = REAL.least
    chunks = 0

    def __call__(self, entry: int, frame: int, chunks: int) -> None:
        self.chunks = chunks
        REAL(entry, frame, chunks)


@kernel
def gathered(x: Vector[T.f32], at: Vector[T.i64], out: Vector[T.f32]) -> None:
    for i in items(out):
        out[i] = x[at[i]]


def timed(call: Callable[[], None], calls: int) -> float:
    """Microseconds a call, the least of `BATCHES` batches of `calls` calls."""
    best = float("inf")
    for _ in range(BATCHES):
        began = time.perf_counter_ns()
        for _ in range(calls):
            call()
        best = min(best, (time.perf_counter_ns() - began) / calls / 1e3)
    return best


def shapes(name: str, call: Callable[[], None], right: Callable[[], bool], counted: Counted, calls: int) -> None:
    """Log one kernel's chunks and time under each pair of settings."""
    for threads, run in SHAPES:
        with krn.configure(**{"schedule.element_threads": threads, "schedule.unroll": run}):
            counted.chunks = 0
            call()
            verdict = "right" if right() else "WRONG"
            log.info(
                "%s, threads a block %s, items a thread %s: %d chunks, %.1f us a call, %s",
                name,
                threads or "256 (unset)",
                run or "16 (unset)",
                counted.chunks,
                timed(call, calls),
                verdict,
            )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    side, count, calls = (int(each) for each in sys.argv[1:4])
    counted = Counted()
    _cpu.fan_out = lambda: counted
    device = next(each for each in krn.devices() if each.kind == "cpu")
    rng = np.random.default_rng(0)
    cube = rng.standard_normal((side, side, side), np.float32)
    table, places = rng.standard_normal(count, np.float32), rng.integers(0, count, count)
    log.info("%s, %d workers", device.target.arch, _cpu.CPU_WORKERS)
    with device:
        x, best = krn.tensor(cube), krn.empty((side, side), dtype=T.i64)
        name, wanted = f"argmax at {side} cubed", cube.argmax(1)
        shapes(name, lambda: argument(x, best, 1.0), lambda: bool((best.numpy() == wanted).all()), counted, calls)
        values, at, out = krn.tensor(table), krn.tensor(places), krn.empty(count, dtype=T.f32)
        name, wanted = f"gather of {count} items", table[places]
        shapes(name, lambda: gathered(values, at, out), lambda: bool((out.numpy() == wanted).all()), counted, calls)


if __name__ == "__main__":
    main()
