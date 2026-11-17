"""Correctness folder C2 (block hand-off) in krn: an inclusive scan of each block's 256 values in shared memory, against
the serial scan of common.py. Each of the eight Hillis-Steele steps reads a neighbour's slot, a barrier orders that read
before the store that refills the slot, and a second barrier orders the store before the next step's reads.

The planted variant without the first barrier is refused at capture on every device, naming the buffer and the barrier
to add; tests/integration/test_planted_barrier_scan.py asserts that refusal.
"""

import numpy as np
from kbench import setup

from krn import Blocks, Vector, block, grid, kernel, shared_array, thread
from krn import types as T

THREADS = 256


@kernel
def scan_block(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    s = shared_array(T.i32, 256)
    t = thread.index().x
    s[t] = x[grid.thread_rank()]
    block.sync()
    for step in range(8):
        offset = 1 << step
        if t >= offset:  # noqa: SIM108 the load stays in the arm that runs; t - offset wraps for lanes below offset
            add = s[t - offset]
        else:
            add = T.i32(0)
        block.sync()
        s[t] += add
        block.sync()
    out[grid.thread_rank()] = s[t]


@setup
def check(data, device):
    (values,) = data.inputs
    x = np.floor(values).astype(np.int32).reshape(-1)
    out = np.zeros_like(x)
    scan_block[device](x, out, launch=Blocks(values.shape[0], threads=THREADS))
    data.check(out.astype(np.float64))
