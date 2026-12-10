"""M1_async_copy_pipeline's timed kernel with a tile block of a given size, by `krn.profile.profile_call`.

The kernel's 8 by 8 tile is held by 32 lanes of 2 registers, and the tile default gives a block 128 threads, so 96
threads of each block walk the loop with nothing to do. `schedule.tile_threads` sets the block: the same kernel at
128, 64 and 32 threads says what those threads cost. Each call is checked against numpy.

argv: the threads of a block, then the rows of each size. Run from a tree's root with
`PYTHONPATH=tests/bench/harness/src:src:.`."""

import logging
import sys
from functools import partial

import numpy as np

import krn
from krn import types as T
from krn.profile import profile_call
from tests.bench.M1_async_copy_pipeline._krn import row_sums_staged

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("async-block")
COLUMNS, CALLS = 1024, 100

threads, *sizes = map(int, sys.argv[1:])
krn.configure(**{"schedule.tile_threads": threads})
device = next(each for each in krn.devices() if each.kind == "gpu")
for rows in sizes:
    host = np.random.default_rng(rows).uniform(0, 1024, (rows, COLUMNS)).astype(np.float32)
    wanted = np.floor(host).astype(np.int32).reshape(rows, COLUMNS // 8, 8).sum(axis=1)
    out = krn.zeros((rows, 8), dtype=T.i32, device=device)
    call = partial(row_sums_staged, krn.tensor(host, device=device), out, 3)
    call()
    verdict = "right" if (out.numpy() == wanted).all() else "WRONG"
    label = f"{threads} threads a block, rows={rows} ({verdict})"
    log.info("\n".join(profile_call(call, device=device, label=label, calls=CALLS).lines(1)))
