"""A pytest plugin that lists the kernels whose runs `narrow-blocks` shortens: `-p narrowed` with this folder on the
path, and `NARROWED` naming the file the lines go to.

Each line is a kernel, the items of its launch, the threads of its block, the items a thread walks and the times the
CPU backend planned it so, for every run under `plan.SHORTEST_RUN`. Only a tree with
`tests/hardware/narrow-blocks.diff` has what it reads (`plan.SHORTEST_RUN`).
"""

import os
from collections import Counter
from pathlib import Path

import pytest

from krn.backends import _cpu
from krn.compiler import plan
from krn.compiler.ir import Kernel
from krn.facts.targets import Target
from krn.frontend.geometry import Geometry, Items

SEEN: Counter[tuple[str, int, int, int]] = Counter()
PLAN = plan.plan


def planned(kernel: Kernel, launch: Geometry, target: Target, *, walked: int = 1) -> plan.Plan:
    """`plan.plan` as the CPU backend calls it, counting the launches it gives a run under the shortest one."""
    chosen = PLAN(kernel, launch, target, walked=walked)
    if isinstance(launch, Items) and chosen.items < plan.SHORTEST_RUN:
        SEEN[kernel.name, launch.count, chosen.threads, chosen.items] += 1
    return chosen


_cpu.plan = planned


def pytest_sessionfinish(session: pytest.Session) -> None:
    """Write the counts, a line a kernel, launch size, block and run."""
    lines = ["\t".join(map(str, (*found, plans))) for found, plans in sorted(SEEN.items())]
    Path(os.environ["NARROWED"]).write_text("".join(f"{line}\n" for line in lines))
