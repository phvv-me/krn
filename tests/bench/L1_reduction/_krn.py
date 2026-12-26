"""KernelBench level 1, the reductions over dimension 1 in krn: an output element a thread. A value reduction is
the tile `x[b, :, j]` reduced by the function passed in; an argument walks the column and keeps the first index of
the largest value times `sign`, 1 for argmax and -1 for argmin."""

from kbench import setup

import krn
from krn import Kernel, Matrix, T, Tensor, items, kernel, math
from tests.bench.common.py.block_operands import measure, place_inputs


@kernel
def reduced[E: T.fp](x: Tensor[E, T.L[3]], y: Matrix[E], *, op: Kernel[..., T.f32]) -> None:
    for b, j in items(y):
        y[b, j] = op(x[b, :, j].to(T.f32))


@kernel
def argument[E: T.fp](x: Tensor[E, T.L[3]], out: Matrix[T.i64], sign: T.f32) -> None:
    for b, c in items(out):
        best = x[b, 0, c].to(T.f32) * sign
        at = 0
        for r in range(x.shape[1]):
            if x[b, r, c].to(T.f32) * sign > best:
                best = x[b, r, c].to(T.f32) * sign
                at = r
        out[b, c] = at


OPS = {"mean": math.mean, "max": math.amax, "min": math.amin}
SIGNS = {"argmax": 1.0, "argmin": -1.0}


@setup
def check(data, bench, device):
    (x,), unpack = place_inputs(data, device)
    op = data.params["op"]
    y = krn.empty((x.shape[0], x.shape[2]), dtype=T.i64 if op in SIGNS else x.dtype, device=device)
    if op in SIGNS:
        measure(bench, unpack, argument, x, y, SIGNS[op])
    else:
        measure(bench, unpack, reduced, x, y, op=OPS[op])
    data.check(y.numpy())
