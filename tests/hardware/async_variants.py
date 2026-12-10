"""M1_async_copy_pipeline's timed kernel beside variants of its body on a GPU, by `krn.profile.profile_call`.

`row_sums_staged` converts each floored element to an integer, which krn checks (a NaN and a value out of range
raise), so each element carries two raise sites. `float_sums` adds the floors as floats and converts each of a
block's 64 sums once: what the checks of each element cost. Each is run with 1 stage and with 3, and checked against
numpy. Logs each variant's steady time and its kernel's device time.

argv: the rows of each size. Run from a tree's root with `PYTHONPATH=tests/bench/harness/src:src:.`."""

import logging
import sys
from functools import partial

import numpy as np

import krn
from krn import Matrix, block, kernel, math, pipelined, zeros
from krn import types as T
from krn.profile import profile_call
from tests.bench.M1_async_copy_pipeline._krn import row_sums_staged

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("async-variants")
COLUMNS, CALLS = 1024, 100


@kernel
def float_sums(a: Matrix[T.f32], out: Matrix[T.i32], stages: int) -> None:
    rows, cols = block.tile(8, 8)
    acc = zeros(T.f32, 8, 8)
    for ks in pipelined(a.shape[1], 8, stages=stages):
        acc += math.floor(a[rows, ks])
    out[rows, cols] = acc.to(T.i32)


device = next(each for each in krn.devices() if each.kind == "gpu")
for rows in map(int, sys.argv[1:]):
    host = np.random.default_rng(rows).uniform(0, 1024, (rows, COLUMNS)).astype(np.float32)
    wanted = np.floor(host).astype(np.int32).reshape(rows, COLUMNS // 8, 8).sum(axis=1)
    a = krn.tensor(host, device=device)
    for variant in (row_sums_staged, float_sums):
        for stages in (3, 1):
            out = krn.zeros((rows, 8), dtype=T.i32, device=device)
            call = partial(variant, a, out, stages)
            call()
            verdict = "right" if (out.numpy() == wanted).all() else "WRONG"
            label = f"{variant.name} stages={stages} rows={rows} ({verdict})"
            log.info("\n".join(profile_call(call, device=device, label=label, calls=CALLS).lines(2)))
