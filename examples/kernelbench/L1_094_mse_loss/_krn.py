"""KernelBench level 1, problem 94 in krn: one item per row, which sums the row's squared differences and adds the row's
share of the mean into a one-element accumulator with an atomic add.
"""

from kbench import setup

import krn
from krn import Matrix, T, Vector, atomic, items, kernel


@kernel
def mse(predictions: Matrix[T.f32], targets: Matrix[T.f32], total: Vector[T.f32], inverse_count: T.f32) -> None:
    for r in items(predictions.shape[0]):
        acc = T.f32(0)
        for c in range(predictions.shape[1]):
            difference = predictions[r, c] - targets[r, c]
            acc = acc + difference * difference
        atomic.add(total, 0, acc * inverse_count)


@setup
def check(data, bench, device):
    predictions, targets = data.inputs
    total = krn.zeros(1, dtype=T.f32, device=device)
    count = predictions.shape[0] * predictions.shape[1]
    bench(mse)(krn.tensor(predictions, device=device), krn.tensor(targets, device=device), total, T.f32(1.0 / count))
    data.check(total.numpy())
