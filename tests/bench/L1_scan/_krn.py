"""KernelBench level 1, the scans along rows in krn, one kernel a scan: the whole matrix as one tile, scanned along
axis 1 by `cumsum` or `cumprod`, flipped before and after for the sum from the right, with `exclusive=True` for the
elements before each one, and through a `where` on the second input for the masked sum."""

from kbench import setup

import krn
from krn import Matrix, T, kernel, math


@kernel
def cumprod_rows(x: Matrix[T.f32], y: Matrix[T.f32]) -> None:
    y[:, :] = x[:, :].cumprod(1)


@kernel
def cumsum_reverse_rows(x: Matrix[T.f32], y: Matrix[T.f32]) -> None:
    y[:, :] = x[:, :].flip(1).cumsum(1).flip(1)


@kernel
def cumsum_exclusive_rows(x: Matrix[T.f32], y: Matrix[T.f32]) -> None:
    y[:, :] = x[:, :].cumsum(1, exclusive=True)


@kernel
def masked_cumsum_rows(x: Matrix[T.f32], mask: Matrix[T.f32], y: Matrix[T.f32]) -> None:
    kept = math.where(mask[:, :] >= 0.5, x[:, :], 0.0)
    y[:, :] = kept.cumsum(1)


VERSIONS = {
    "L1_090_cumprod": cumprod_rows,
    "L1_091_cumsum_reverse": cumsum_reverse_rows,
    "L1_092_cumsum_exclusive": cumsum_exclusive_rows,
    "L1_093_masked_cumsum": masked_cumsum_rows,
}


@setup
def check(data, bench, device):
    x, *_ = data.inputs
    y = krn.empty(x.shape, dtype=T.f32, device=device)
    bench(VERSIONS[data.problem])(*(krn.tensor(v, device=device) for v in data.inputs), y)
    data.check(y.numpy())
