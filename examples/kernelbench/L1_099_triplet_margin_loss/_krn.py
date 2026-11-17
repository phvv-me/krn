"""KernelBench level 1, problem 99 in krn: one item per row, which sums the squared differences of its two distances,
takes the hinge of their difference and adds the row's share of the mean into a one-element accumulator with an atomic
add.
"""

from kbench import setup

import krn
from krn import Matrix, T, Vector, atomic, items, kernel, math


@kernel
def triplet(
    anchor: Matrix[T.f32],
    positive: Matrix[T.f32],
    negative: Matrix[T.f32],
    total: Vector[T.f32],
    inverse_rows: T.f32,
) -> None:
    for r in items(anchor.shape[0]):
        to_positive = T.f32(0)
        to_negative = T.f32(0)
        for c in range(anchor.shape[1]):
            d_positive = anchor[r, c] - positive[r, c] + T.f32(0.000001)
            d_negative = anchor[r, c] - negative[r, c] + T.f32(0.000001)
            to_positive = to_positive + d_positive * d_positive
            to_negative = to_negative + d_negative * d_negative
        hinge = math.sqrt(to_positive) - math.sqrt(to_negative) + T.f32(1.0)
        atomic.add(total, 0, max(hinge, T.f32(0)) * inverse_rows)


@setup
def check(data, bench, device):
    anchor, positive, negative = data.inputs
    total = krn.zeros(1, dtype=T.f32, device=device)
    bench(triplet)(
        krn.tensor(anchor, device=device),
        krn.tensor(positive, device=device),
        krn.tensor(negative, device=device),
        total,
        T.f32(1.0 / anchor.shape[0]),
    )
    data.check(total.numpy())
