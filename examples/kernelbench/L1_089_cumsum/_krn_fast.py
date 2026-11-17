"""KernelBench level 1, problem 89 in krn, the written-kernel route: one block per row, a block inclusive scan per
256-lane chunk, and the chunk total carried into the next chunk. `_krn_library.py` is the library route, the host call
`x.cumsum(axis=1)`. krn has no tile-level cumulative sum, so the `cg` block scan does each chunk.
"""

import numpy as np
from kbench import setup

import krn
from krn import Blocks, Matrix, cg, grid, kernel
from krn import types as T


@kernel
def cumsum_rows(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    group = cg.this_thread_block()
    row = grid.block_rank()
    carry = T.f32(0)
    for start in range(0, x.shape[1], 256):
        i = start + group.thread_rank()
        value = x[row, i] if i < x.shape[1] else T.f32(0)
        scan = group.inclusive_scan(value, cg.plus)
        if i < x.shape[1]:
            out[row, i] = carry + scan
        carry += group.reduce(value, cg.plus)


@setup
def check(data, bench, device):
    (x,) = data.inputs
    out = krn.tensor(np.zeros(x.shape, np.float32), device=device)
    launch = Blocks(x.shape[0], threads=256)
    bench(cumsum_rows[device])(krn.tensor(x, device=device), out, launch=launch)
    data.check(out.numpy())
