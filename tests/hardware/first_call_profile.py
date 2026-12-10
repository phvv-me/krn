"""Where a cell's first call goes: `profile_cell.Cell` made under cProfile, then its functions by their own time.

A kbench session reads device memory on a second thread, and cProfile charges that thread's time to whatever frame
it interrupts, so a session's profile cannot split a slow first call. This makes the first call alone on one
thread: libNVVM, the PTX assembler and the linker each show as one C call with its own time, beside krn's passes.
argv: how many functions to list, then profile_cell's own arguments (the version file, the size class, the type,
the device kind, then the problem for a folder of several). `KEEP=<folder>` keeps the kernel's files as there. Run
from a tree's root with `PYTHONPATH=tests/bench/harness/src:src:.` and this folder."""

import cProfile
import io
import logging
import pstats
import sys
import time

from profile_cell import Cell

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("first-call")

count, *cell = sys.argv[1:]
profile, began = cProfile.Profile(), time.perf_counter()
profile.runcall(Cell, *cell)
log.info("first call of %s: %.1f s", " ".join(cell[1:]), time.perf_counter() - began)
listing = io.StringIO()
pstats.Stats(profile, stream=listing).sort_stats(pstats.SortKey.TIME).print_stats(int(count))
log.info(listing.getvalue())
