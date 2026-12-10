"""The peak resident bytes of building one bench row's data, its inputs and float64 reference: argv folder, problem,
size class and dtype, with the harness under test first on PYTHONPATH. `MB_JOB_MEMORY_BYTES` scales the host budget
down with the sizes, so a check sized for a large host runs at a fraction of its size: L1_055 at batch 10 in bfloat16
on a sixteenth of the M4 Pro peaked at 1,163 MB of 1,611 with 8 sampled rows and 501 MB with 3 (check-rows.diff)."""

import logging
import resource
import sys
import time
from pathlib import Path

from kbench.capacity import host_memory_budget
from kbench.common import Common
from kbench.data import Data

logging.basicConfig(level=logging.INFO, format="%(message)s")
folder, problem, size, dtype = sys.argv[1:5]
common = Common.load(Path(folder), problem)
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
start = time.perf_counter()
data = Data(common, size, dtype)
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
# ru_maxrss counts bytes on macOS and KiB on Linux
scale = 1 if sys.platform == "darwin" else 1024
rows = "all" if isinstance(data.rows, slice) else len(data.rows)
logging.info(
    "%s %s %s: rows %s of %s, expected %.0f MB, work %.0f MB, budget %.0f MB, peak %.0f MB (from %.0f), %.1f s",
    problem,
    size,
    dtype,
    rows,
    data.extent,
    0 if data.expected is None else data.expected.nbytes / 1e6,
    common.work.nbytes(common.at(size)) / 1e6,
    host_memory_budget() / 1e6,
    peak * scale / 1e6,
    before * scale / 1e6,
    time.perf_counter() - start,
)
