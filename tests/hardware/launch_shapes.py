"""Logs how the CPU launches of a tensor method are cut: each kernel's plan, the chunks of a warm call and its time.

For the row scans of a matrix (L1_089's scan declared in a kernel, then the methods `cumsum`, reverse, exclusive and
`cumprod`), with its sum over the same axis and an empty tensor of its shape as controls, on the CPU device: the
kernels the first call plans, with the threads of a block, the run of a thread, the grid and the elements an item
walks; the chunks of each launch of a warm call (none: the launch ran on the calling thread); and the least time of a
call. A scan method returns a new tensor, so the empty tensor reads what the allocation costs. Run from a tree's root
with `PYTHONPATH=tests/bench/harness/src:src:.`; argv: the rows, the row's length and the calls a batch."""

import logging
import sys
from collections.abc import Callable

import numpy as np
from krn.runtime.fan_out import FanOut, fan_out

import krn
from krn.backends import _cpu
from krn.compiler import plan as planning
from krn.compiler.ir import Kernel
from krn.facts.targets import Target
from krn.frontend.geometry import Geometry
from tests.bench.L1_089_cumsum._krn import cumsum_rows
from tests.hardware.run_rounding import timed

log = logging.getLogger("launch_shapes")
REAL = fan_out()
PLAN = _cpu.plan


class Chunks(FanOut):
    """The host's fan-out, keeping the chunks of every launch it ran."""

    least = REAL.least

    def __init__(self) -> None:
        self.seen: list[int] = []

    def __call__(self, entry: int, frame: int, chunks: int) -> None:
        self.seen.append(chunks)
        REAL(entry, frame, chunks)


class Plans:
    """The CPU plan, keeping a line for every launch it planned."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    def __call__(self, kernel: Kernel, launch: Geometry, target: Target, *, walked: int = 1) -> planning.Plan:
        made = PLAN(kernel, launch, target, walked=walked)
        shape = f"{made.threads} threads a block, run {made.items}, grid {made.grid}, an item walks {walked}"
        self.seen.append(f"{kernel.name}: {shape}")
        return made


def shaped(name: str, call: Callable[[], None], chunks: Chunks, plans: Plans, calls: int) -> None:
    """Log one method's plans, the chunks of a warm call and its time."""
    plans.seen.clear()
    call()
    planned = "; ".join(plans.seen) or "no CPU plan"
    chunks.seen.clear()
    call()
    cut = list(chunks.seen)
    log.info("%s: %s; chunks of a warm call %s; %.1f us a call", name, planned, cut, timed(call, calls))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rows, length, calls = (int(each) for each in sys.argv[1:4])
    chunks, plans = Chunks(), Plans()
    _cpu.fan_out, _cpu.plan = (lambda: chunks), plans
    device = next(each for each in krn.devices() if each.kind == "cpu")
    log.info("%s, %d workers, %d rows of %d", device.target.arch, _cpu.CPU_WORKERS, rows, length)
    with device:
        x = krn.tensor(np.random.default_rng(0).standard_normal((rows, length), np.float32))
        out = krn.empty((rows, length), dtype=x.dtype)
        cases: dict[str, Callable[[], None]] = {
            "cumsum declared in a kernel (L1_089)": lambda: cumsum_rows(x, out, acc=x.dtype),
            "cumsum": lambda: x.cumsum(1),
            "reverse cumsum": lambda: x.cumsum(1, reverse=True),
            "exclusive cumsum": lambda: x.cumsum(1, exclusive=True),
            "cumprod": lambda: x.cumprod(1),
            "sum": lambda: x.sum(1),
            "an empty tensor of the same shape": lambda: krn.empty((rows, length), dtype=x.dtype),
        }
        for name, call in cases.items():
            shaped(name, call, chunks, plans, calls)


if __name__ == "__main__":
    main()
