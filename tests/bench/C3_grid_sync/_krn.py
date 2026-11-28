"""Correctness folder C3 (grid sync) in krn: every thread stores a value, grid.sync() orders the stores of all blocks
before any read, and each thread sums what every block stored at its position, against the reference of common.py.

grid.sync() needs a cooperative launch, which the call makes the kernel. Apple and the CPU have no grid barrier, so the
launch is refused by name at capture, naming grid.sync, the target and the cooperative launch it needs. That refusal is
this version's named error, and the row is unsupported. tests/integration/test_async_feature_refusals.py asserts the
same refusal on every device that lacks GRID_SYNC.
"""

import numpy as np
from kbench import setup
from kbench.plugin import NamedRefusal

import krn
from krn import Blocks, Vector, grid, kernel
from krn import types as T
from krn.errors import TargetError

THREADS = 256


@kernel
def grid_sum(x: Vector[T.i32], stored: Vector[T.i32], out: Vector[T.i32], blocks: int) -> None:
    i = grid.thread_rank()
    t = i % 256
    stored[i] = x[i] + 1
    grid.sync()
    total = 0
    for k in range(blocks):
        total += stored[k * 256 + t]
    out[i] = total


@setup
def check(data, bench, device):
    (values,) = data.inputs
    x = krn.tensor(np.floor(values).astype(np.int32), device=device)
    stored, out = (krn.zeros(values.size, dtype=T.i32, device=device) for _ in range(2))
    blocks = values.size // THREADS
    try:
        bench(grid_sum[device])(x, stored, out, blocks, launch=Blocks(blocks, threads=THREADS))
    except TargetError as error:
        assert "grid.sync" in str(error) and device.target.arch in str(error), str(error)
        raise NamedRefusal(f"unsupported on {device.target.arch}: {error.reason}") from error
    data.check(out.numpy().astype(np.float64))
