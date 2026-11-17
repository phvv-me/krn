"""KernelBench level 1, problem 40 in krn, the written-kernel route: LayerNorm over the three trailing axes. The host
flattens each sample to one row, a view for contiguous input, and one block normalizes a row. The block's lanes share
the row, lane k taking columns k, k + lanes and so on, and meet in two block reductions: the sum for the mean, then the
centered sum of squares for the variance. A third walk writes the normalized values."""

from kbench import setup

import krn
from krn import Blocks, Const, Matrix, block, cg, kernel, math
from krn import types as T

LANES = 1024


@kernel
def layer_norm_rows(x: Matrix[T.f32], y: Matrix[T.f32], lanes: Const[int]) -> None:
    group = cg.this_thread_block()
    r, lane = block.index().x, block.thread_rank()
    total = T.f32(0)
    for c in range(lane, x.shape[1], lanes):
        total += x[r, c]
    mean = group.reduce(total, cg.plus) / x.shape[1]
    squares = T.f32(0)
    for c in range(lane, x.shape[1], lanes):
        squares += (x[r, c] - mean) * (x[r, c] - mean)
    scale = math.rsqrt(group.reduce(squares, cg.plus) / x.shape[1] + 1e-5)
    for c in range(lane, x.shape[1], lanes):
        y[r, c] = (x[r, c] - mean) * scale


@setup
def check(data, bench, device):
    (x,) = data.inputs
    rows = krn.tensor(x.reshape(x.shape[0], -1), device=device)
    y = krn.empty(rows.shape, dtype=T.f32, device=device)
    bench(layer_norm_rows[device])(rows, y, LANES, launch=Blocks(x.shape[0], threads=LANES))
    data.check(y.numpy().reshape(x.shape))
