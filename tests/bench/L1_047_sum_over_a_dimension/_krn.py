"""KernelBench level 1, problem 47 in krn: one item per output (batch, j), which sums its column of dim1 entries as a
declared reduction over the input viewed as (batch, dim1, dim2), so the column is a strided tile of the input."""

from kbench import setup

import krn
from krn import Matrix, T, Tensor, items, kernel
from tests.bench.common.py.block_operands import measure, place_inputs


@kernel
def sum_over_dim1[E: T.fp](x: Tensor[E, T.L[3]], y: Matrix[E]) -> None:
    for b, j in items(y):
        y[b, j] = x[b, :, j].to(T.f32).sum().to(y.dtype)


@setup
def check(data, bench, device):
    (x,), unpack = place_inputs(data, device)
    y = krn.empty((x.shape[0], x.shape[2]), dtype=x.dtype, device=device)
    measure(bench, unpack, sum_over_dim1, x, y)
    data.check(y.numpy().reshape(x.shape[0], 1, x.shape[2]))
