"""Where a kbench session's host time goes: the session under cProfile, then its functions by cumulative time.

A cell whose first call takes a minute spends it in one of krn's passes, the vendor's IR compiler, its assembler or
its linker, and the kept steps time only the first. argv: how many functions to list, then the session's pytest
arguments. Run from a tree's root with the session's `PYTHONPATH`; the exit is the session's."""

import cProfile
import io
import logging
import pstats
import sys

import pytest

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("session-profile")

count, *arguments = sys.argv[1:]
profile = cProfile.Profile()
code = profile.runcall(pytest.main, arguments)
listing = io.StringIO()
pstats.Stats(profile, stream=listing).sort_stats(pstats.SortKey.CUMULATIVE).print_stats(int(count))
log.info(listing.getvalue())
sys.exit(code)
