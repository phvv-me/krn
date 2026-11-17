"""KernelBench level 1, problem 95 in krn: one item per row, which computes the row's log-sum-exp with the
online maximum,
reads its target logit, and adds the row's share of the mean into a one-element accumulator with an atomic add.
"""

from kbench import setup

import krn
from krn import Matrix, T, Vector, atomic, items, kernel, math


@kernel
def cross_entropy(logits: Matrix[T.f32], targets: Vector[T.f32], total: Vector[T.f32], inverse_rows: T.f32) -> None:
    for r in items(logits.shape[0]):
        peak = logits[r, 0]
        scale = T.f32(0)
        for c in range(logits.shape[1]):
            new = max(peak, logits[r, c])
            scale = scale * math.exp(peak - new) + math.exp(logits[r, c] - new)
            peak = new
        label = min(T.i64(targets[r] * T.f32(logits.shape[1])), logits.shape[1] - 1)
        atomic.add(total, 0, (peak + math.log(scale) - logits[r, label]) * inverse_rows)


@setup
def check(data, bench, device):
    logits, targets = data.inputs
    total = krn.zeros(1, dtype=T.f32, device=device)
    bench(cross_entropy)(
        krn.tensor(logits, device=device), krn.tensor(targets, device=device), total, T.f32(1.0 / logits.shape[0])
    )
    data.check(total.numpy())
