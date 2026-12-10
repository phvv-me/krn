"""A short call's time by batch size and by what closes the batch: one leaderboard cell of a krn version (made as
`profile_cell.py` makes it), timed in batches of 1 to 2,048 back-to-back calls that end in krn's own `device.sync` and
in the synchronize kbench closes a krn batch with (the context's alone on CUDA, which runs none of krn's own
bookkeeping), the median of 9 batches each. Then the host functions of 64-call batches under kbench's synchronize, and
the threads alive at the end.

argv: the version file, the size class, the type (`-` for the folder's own), the device kind, then the problem for a
folder of several. Run from a tree's root with `PYTHONPATH=tests/bench/harness/src:src:.:tests/hardware`."""

import cProfile
import io
import logging
import pstats
import statistics
import sys
import threading
import time
from collections.abc import Callable

from profile_cell import Cell

from krn.profile.bench.host import timer_of

log = logging.getLogger("ladder")
LADDER = (1, 8, 64, 256, 512, 2048)
BATCHES = 9
PROFILED_CALLS, PROFILED_BATCHES = 64, 60


def batch(call: Callable[[], None], calls: int, barrier: Callable[[], None]) -> float:
    """The microseconds a call of a batch of `calls` back-to-back calls.

    The barrier runs before the clock starts and again inside it, after the last call."""
    barrier()
    began = time.perf_counter()
    for _ in range(calls):
        call()
    barrier()
    return (time.perf_counter() - began) * 1e6 / calls


def traced(call: Callable[[], None], barrier: Callable[[], None]) -> str:
    """The host functions of `PROFILED_BATCHES` batches of `PROFILED_CALLS` calls, by their own time."""
    host = cProfile.Profile()
    host.enable()
    took = [batch(call, PROFILED_CALLS, barrier) for _ in range(PROFILED_BATCHES)]
    host.disable()
    text = io.StringIO()
    pstats.Stats(host, stream=text).sort_stats("tottime").print_stats(16)
    return f"traced, {PROFILED_CALLS} calls a batch: {statistics.median(took):.2f} us a call\n{text.getvalue()}"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cell = Cell(*sys.argv[1:])
    barriers = {"device.sync": cell.device.sync, "kbench": timer_of(cell.device).synchronize}
    for name, barrier in barriers.items():
        steps = {calls: statistics.median(batch(cell.call, calls, barrier) for _ in range(BATCHES)) for calls in LADDER}
        log.info("%s, %s: %s us a call", cell.label, name, ", ".join(f"{c}: {us:.2f}" for c, us in steps.items()))
    log.info("kbench, %s", traced(cell.call, barriers["kbench"]))
    log.info("threads: %s", ", ".join(sorted(thread.name for thread in threading.enumerate())))


if __name__ == "__main__":
    main()
