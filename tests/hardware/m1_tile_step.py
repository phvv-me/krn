"""M1_async_copy_pipeline's row sums at krn's 8 by 8 tile against a 128-column step, both read ahead in registers.

The GH200 board's krn row reads 305 GB/s at a million rows where Triton's 128-column ring with cp.async reads 3.4 TB/s.
A wider step with no asynchronous copy splits the tile shape from the missing copy: it reads the same bytes and sums
each whole row, since a tile has no reshape in a kernel. Logs each variant's time and bandwidth over bfloat16 rows of
1024 columns, after checking it against NumPy. A blocked layout cannot be asked for (`relayout` is a planned-stage
decision the IL refuses in a kernel), so it has no variant here.

argv: the row count (default 1,000,000). Run with `mb run --env krn python -m tests.hardware.m1_tile_step`.
"""

import logging
import sys
import time

import ml_dtypes
import numpy as np

import krn
from krn import Matrix, block, kernel, math, pipelined, zeros
from krn import types as T

log = logging.getLogger("m1_tile_step")
COLS, CALLS = 1024, 20


@kernel
def narrow[E: T.fp](a: Matrix[E], out: Matrix[T.i32]) -> None:
    rows, cols = block.tile(8, 8)
    acc = zeros(T.i32, 8, 8)
    for ks in pipelined(a.shape[1], 8, stages=3):
        acc += math.floor(a[rows, ks].to(T.f32)).to(T.i32)
    out[rows, cols] = acc


@kernel
def wide[E: T.fp](a: Matrix[E], out: Matrix[T.i32]) -> None:
    rows, cols = block.tile(8, 1)
    acc = zeros(T.i32, 8, 128)
    for ks in pipelined(a.shape[1], 128, stages=3):
        acc += math.floor(a[rows, ks].to(T.f32)).to(T.i32)
    out[rows, cols] = acc.sum(axis=1, keepdims=True)


def main() -> None:
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
    device = krn.device()
    host = np.random.default_rng(1).uniform(0, 1024, (count, COLS)).astype(ml_dtypes.bfloat16)
    want = np.floor(host.astype(np.float32)).astype(np.int64).reshape(count, -1, 8).sum(axis=1)
    values = krn.tensor(host, device=device)
    for name, variant, sums in (("narrow", narrow, want), ("wide", wide, want.sum(axis=1, keepdims=True))):
        out = krn.zeros(sums.shape, dtype=T.i32, device=device)
        variant(values, out)
        np.testing.assert_array_equal(out.numpy(), sums, err_msg=name)
        device.sync()
        start = time.perf_counter()
        for _ in range(CALLS):
            variant(values, out)
        device.sync()
        seconds = (time.perf_counter() - start) / CALLS
        log.info("%s %s: %.3f ms, %.0f GB/s", device.target.arch, name, seconds * 1e3, host.nbytes / seconds / 1e9)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
