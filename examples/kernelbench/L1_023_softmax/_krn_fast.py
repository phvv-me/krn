"""KernelBench level 1, problem 23 in krn, the written-kernel route: the softmax of each row, one block per row.
The block's lanes share the row, lane k taking columns k, k + lanes and so on, so neighboring lanes read neighboring
columns. Each lane keeps the online maximum and scaled sum of its columns, two block reductions join them, and a second
walk writes the normalized values: two reads and one write of the row, for any row length. `_krn.py` is the form with
one item per row and `_krn_library.py` the library route, `x.softmax(axis=1)`.
"""

from kbench import setup

import krn
from krn import Blocks, Const, Matrix, block, cg, kernel, math
from krn import types as T

LANES = 1024


@kernel
def softmax_rows(x: Matrix[T.f32], y: Matrix[T.f32], lanes: Const[int]) -> None:
    group = cg.this_thread_block()
    r, lane = block.index().x, block.thread_rank()
    peak, total = T.f32(-math.inf), T.f32(0)
    for c in range(lane, x.shape[1], lanes):
        new = max(peak, x[r, c])
        total = total * math.exp(peak - new) + math.exp(x[r, c] - new)
        peak = new
    top = group.reduce(peak, cg.greater)
    scale = T.f32(1) / group.reduce(total * math.exp(peak - top), cg.plus)
    for c in range(lane, x.shape[1], lanes):
        y[r, c] = math.exp(x[r, c] - top) * scale


@setup
def check(data, bench, device):
    (x,) = data.inputs
    y = krn.empty(x.shape, dtype=T.f32, device=device)
    bench(softmax_rows[device])(krn.tensor(x, device=device), y, LANES, launch=Blocks(x.shape[0], threads=LANES))
    data.check(y.numpy())
