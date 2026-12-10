"""A pytest plugin that lists how each test's CPU launches were cut: `-p launch_cuts` with this folder on the path,
and `LAUNCH_CUTS` naming the file the lines go to.

A line is a test, the kernels the CPU backend planned for it (the threads of a block, the run of a thread, the grid
and the elements an item walks, with the times each was planned), and the launches that fanned out, counted by
their chunks. A launch that ran on the calling thread fans out nothing, so a test with plans and no chunks ran
every launch on one core, and a test whose launches all have few chunks left most of the cores idle."""

import os
from collections import Counter
from pathlib import Path

import pytest

from krn.backends import _cpu
from krn.compiler import plan as planning
from krn.compiler.ir import Kernel
from krn.facts.targets import Target
from krn.frontend.geometry import Geometry
from krn.runtime.fan_out import FanOut, fan_out

REAL = fan_out()
PLAN = _cpu.plan


class Chunks(FanOut):
    """The host's fan-out, keeping the chunks of every launch it ran."""

    least = REAL.least

    def __call__(self, entry: int, frame: int, chunks: int) -> None:
        self.seen.append(chunks)
        REAL(entry, frame, chunks)

    def __init__(self) -> None:
        self.seen: list[int] = []


class Plans:
    """The CPU plan, keeping a line for every launch it planned."""

    def __call__(
        self, kernel: Kernel, launch: Geometry, target: Target, *, tile_threads: int | None = None, walked: int = 1
    ) -> planning.Plan:
        made = PLAN(kernel, launch, target, tile_threads=tile_threads, walked=walked)
        shape = f"{made.threads} threads a block, run {made.items}, grid {made.grid}, an item walks {walked}"
        self.seen.append(f"{kernel.name}: {shape}")
        return made

    def __init__(self) -> None:
        self.seen: list[str] = []


class Launches:
    """The plugin: the plans and the chunks of each test, a line a test, written when the session ends."""

    def __init__(self, path: Path) -> None:
        self.path, self.chunks, self.plans = path, Chunks(), Plans()
        self.lines: list[str] = []
        _cpu.fan_out, _cpu.plan = (lambda: self.chunks), self.plans

    def pytest_runtest_teardown(self, item: pytest.Item) -> None:
        """Keep the test's line and start the next test's counts."""
        planned = "; ".join(f"{line} x{times}" for line, times in Counter(self.plans.seen).items())
        cut = ", ".join(f"{times} of {chunks} chunks" for chunks, times in sorted(Counter(self.chunks.seen).items()))
        self.lines.append(f"{item.nodeid}\t{planned or 'no CPU plan'}\t{cut or 'no fan-out'}\n")
        self.plans.seen.clear()
        self.chunks.seen.clear()

    def pytest_sessionfinish(self) -> None:
        self.path.write_text("".join(self.lines))


def pytest_configure(config: pytest.Config) -> None:
    config.pluginmanager.register(Launches(Path(os.environ["LAUNCH_CUTS"])))
