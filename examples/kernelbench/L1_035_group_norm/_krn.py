"""KernelBench level 1, problem 35 in krn: one item per (sample, group). Each group is a contiguous row of the input
viewed as (samples times groups) rows, so the item takes its mean and biased variance in two serial passes, then writes
every element normalized.
"""

import numpy as np
from kbench import setup

import krn
from krn import Matrix, T, items, kernel, math

GROUPS = 8


@kernel
def group_norm(x: Matrix[T.f32], y: Matrix[T.f32], inverse_count: T.f32) -> None:
    for g in items(x.shape[0]):
        total = T.f32(0)
        for i in range(x.shape[1]):
            total = total + x[g, i]
        mean = total * inverse_count
        spread = T.f32(0)
        for i in range(x.shape[1]):
            deviation = x[g, i] - mean
            spread = spread + deviation * deviation
        scale = 1.0 / math.sqrt(spread * inverse_count + 0.00001)
        for i in range(x.shape[1]):
            y[g, i] = (x[g, i] - mean) * scale


@setup
def check(data, bench, device):
    (x,) = data.inputs
    rows = np.ascontiguousarray(x.reshape(x.shape[0] * GROUPS, -1))
    y = krn.empty((rows.shape[0], rows.shape[1]), dtype=T.f32, device=device)
    bench(group_norm)(krn.tensor(rows, device=device), y, T.f32(1.0 / rows.shape[1]))
    data.check(y.numpy().reshape(x.shape))
