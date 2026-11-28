"""KernelBench level 1, the reductions over dimension 1 in krn: an output element a thread. A value reduction is
the tile `x[b, :, j]` reduced by the function passed in; an argument walks the column and keeps the first index of
the largest value times `sign`, 1 for argmax and -1 for argmin."""

from kbench import setup

import krn
from krn import Matrix, T, Tensor, items, kernel, math


@kernel
def reduced(x: Tensor[T.f32, T.L[3]], y: Matrix[T.f32], *, op) -> None:
    for b, j in items(y.shape[0], y.shape[1]):
        y[b, j] = op(x[b, :, j])


@kernel
def argument(x: Tensor[T.f32, T.L[3]], out: Matrix[T.i64], sign: T.f32) -> None:
    for b, c in items(out.shape[0], out.shape[1]):
        best = x[b, 0, c] * sign
        at = 0
        for r in range(x.shape[1]):
            if x[b, r, c] * sign > best:
                best = x[b, r, c] * sign
                at = r
        out[b, c] = at


OPS = {"mean": math.mean, "max": math.amax, "min": math.amin}
SIGNS = {"argmax": 1.0, "argmin": -1.0}


@setup
def check(data, bench, device):
    (x,) = data.inputs
    op = data.params["op"]
    y = krn.empty((x.shape[0], x.shape[2]), dtype=T.i64 if op in SIGNS else T.f32, device=device)
    if op in SIGNS:
        bench(argument)(krn.tensor(x, device=device), y, SIGNS[op])
    else:
        bench(reduced)(krn.tensor(x, device=device), y, op=OPS[op])
    data.check(y.numpy())
