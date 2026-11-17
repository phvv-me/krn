"""KernelBench level 1, problem 52 in krn: one item per output column, which walks its column once keeping the first
smallest value and its index. A strict comparison keeps the first index on a tie, as torch does.
"""

from kbench import setup

import krn
from krn import Matrix, T, Tensor, items, kernel


@kernel
def argmin_dim1(x: Tensor[T.f32, T.L[3]], out: Matrix[T.i64]) -> None:
    for b, c in items(out.shape[0], out.shape[1]):
        best = x[b, 0, c]
        at = T.i64(0)
        for r in range(x.shape[1]):
            if x[b, r, c] < best:
                best = x[b, r, c]
                at = r
        out[b, c] = at


@setup
def check(data, bench, device):
    (x,) = data.inputs
    out = krn.empty((x.shape[0], x.shape[2]), dtype=T.i64, device=device)
    bench(argmin_dim1)(krn.tensor(x, device=device), out)
    data.check(out.numpy())
