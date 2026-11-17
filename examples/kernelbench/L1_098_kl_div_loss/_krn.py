"""KernelBench level 1, problem 98 in krn: one item per row, which sums the row's t (log t - log p) terms and adds the
row's share of the batch mean into a one-element accumulator with an atomic add. The rows are normalized on the host
first.
"""

from kbench import setup

import krn
from krn import Matrix, T, Vector, atomic, items, kernel, math


@kernel
def kl_batchmean(p: Matrix[T.f32], t: Matrix[T.f32], total: Vector[T.f32], inverse_rows: T.f32) -> None:
    for r in items(p.shape[0]):
        acc = T.f32(0)
        for c in range(p.shape[1]):
            acc = acc + t[r, c] * (math.log(t[r, c]) - math.log(p[r, c]))
        atomic.add(total, 0, acc * inverse_rows)


@setup
def check(data, bench, device):
    predictions, targets = (x / x.sum(axis=1, keepdims=True) for x in data.inputs)
    total = krn.zeros(1, dtype=T.f32, device=device)
    bench(kl_batchmean)(
        krn.tensor(predictions, device=device),
        krn.tensor(targets, device=device),
        total,
        T.f32(1.0 / predictions.shape[0]),
    )
    data.check(total.numpy())
