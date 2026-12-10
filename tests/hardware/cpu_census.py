"""Every CPU launch of a leaderboard session whose blocks hold more than one thread, by test: whether its kernel joins
a barrier or a collective (`joins`, else `free`), its kernel, grid, threads and the items a thread walks. A CPU runs a
block's threads one after another, each a frame a barrier suspends, so a joining block of 128 threads cost the line
functions 60 times their time (cpu-line-tiles.diff): the census names every such launch of the leaderboard in one
session, before any timing. argv: the session's pytest arguments, from a tree whose harness is first on PYTHONPATH,
for example `tests/bench --confcutdir=tests/bench -p no:cacheprovider --bench-languages krn,krn_library --bench-places
neon --bench-size small --bench-run-seconds 3`; a run budget under a second fails rows as overruns."""

import logging
import sys
from collections import defaultdict

import pytest

from krn.backends._cpu import Called
from krn.compiler.space import joins

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("census")
current = ["collection"]
wide: defaultdict[str, set[str]] = defaultdict(set)
step = Called.step.func


def logged(self: Called) -> int:
    x, y, z, threads = self.geometry
    if threads > 1:
        kernel = self.program.kernel
        joined = "joins" if joins(kernel.body) else "free"
        wide[current[0]].add(f"{joined} {kernel.name} grid {x}x{y}x{z} threads {threads} items {self.items}")
    return step(self)


class Census:
    """Names the test each launch belongs to."""

    def pytest_runtest_setup(self, item: pytest.Item) -> None:
        current[0] = item.nodeid


Called.step = property(logged)
code = pytest.main(sys.argv[1:], plugins=[Census()])
for test, launches in sorted(wide.items()):
    log.info("%s", test)
    for launch in sorted(launches):
        log.info("    %s", launch)
joining = sum(any(launch.startswith("joins") for launch in launches) for launches in wide.values())
log.info("%d tests launch blocks of several threads on the CPU, %d of them joining", len(wide), joining)
sys.exit(code)
