"""A pytest plugin that lists the CPU launches `counted-item-work` cuts differently: `-p weighed` with this folder
on the path, and `WEIGHED` naming the file the lines go to.

Each line is a test, a kernel, the grid and threads of its launch, the items a thread walks, the weight of an item
before the diff and with it, the blocks of a chunk under each (all the blocks: one chunk on the caller) and the
launches counted, for every launch whose chunks differ. Only a tree with `tests/hardware/counted-item-work.diff` has
what it reads (`_cpu._arithmetic`)."""

import os
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import pytest

from krn.backends import _cpu
from krn.compiler.ir import Binary, Kernel, Math, Select, Unary
from krn.compiler.numerics import expressions
from krn.runtime.api import HostArgument

STEP = _cpu._step


class Before:
    """A program as `_cpu._step` reads it, with the weight an item had before the diff."""

    def __init__(self, program: _cpu.Program) -> None:
        self.kernel: Kernel = program.kernel
        self.looped = program.looped
        work = sum(
            _cpu.MATH_ARITHMETIC if isinstance(found, Math) else isinstance(found, Binary | Unary | Select)
            for found in expressions(program.kernel)
        )
        self.weight = max(1, work // _cpu.ITEM_ARITHMETIC)


class Moves:
    """The plugin: every launch stepped under both weights, the ones that differ counted a test."""

    def __call__(
        self, program: _cpu.Program, geometry: tuple[int, int, int, int], items: int, arguments: Sequence[HostArgument]
    ) -> int:
        chosen = STEP(program, geometry, items, arguments)
        before = self.programs.setdefault(id(program), Before(program))
        old = STEP(before, geometry, items, arguments)
        if old != chosen:
            self.seen[self.test, program.kernel.name, geometry, items, before.weight, program.weight, old, chosen] += 1
        return chosen

    def __init__(self, path: Path) -> None:
        self.path, self.test = path, ""
        self.programs: dict[int, Before] = {}
        self.seen: Counter[tuple[str, str, tuple[int, int, int, int], int, int, int, int, int]] = Counter()
        _cpu._step = self

    def pytest_runtest_setup(self, item: pytest.Item) -> None:
        self.test = item.nodeid

    def pytest_sessionfinish(self) -> None:
        lines = ["\t".join(map(str, (*found, launches))) for found, launches in sorted(self.seen.items())]
        self.path.write_text("".join(f"{line}\n" for line in lines))


def pytest_configure(config: pytest.Config) -> None:
    config.pluginmanager.register(Moves(Path(os.environ["WEIGHED"])))
