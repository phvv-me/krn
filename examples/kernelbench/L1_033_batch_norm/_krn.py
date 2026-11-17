"""KernelBench level 1, problem 33 in krn: one item per channel. The item takes the channel's mean and biased
variance over its batch and spatial axes in two serial passes, then writes every element normalized. The per-channel
item is the shortest correct form; splitting each channel over blocks is the speed phase.
"""

import numpy as np
from kbench import setup

import krn
from krn import T, Tensor, items, kernel, math


@kernel
def batch_norm(x: Tensor[T.f32, T.L[4]], y: Tensor[T.f32, T.L[4]], inverse_count: T.f32) -> None:
    for ch in items(x.shape[1]):
        total = T.f32(0)
        for n in range(x.shape[0]):
            for i in range(x.shape[2]):
                for j in range(x.shape[3]):
                    total = total + x[n, ch, i, j]
        mean = total * inverse_count
        spread = T.f32(0)
        for n in range(x.shape[0]):
            for i in range(x.shape[2]):
                for j in range(x.shape[3]):
                    deviation = x[n, ch, i, j] - mean
                    spread = spread + deviation * deviation
        scale = 1.0 / math.sqrt(spread * inverse_count + 0.00001)
        for n in range(x.shape[0]):
            for i in range(x.shape[2]):
                for j in range(x.shape[3]):
                    y[n, ch, i, j] = (x[n, ch, i, j] - mean) * scale


@setup
def check(data, bench, device):
    (x,) = data.inputs
    y = krn.empty(x.shape, dtype=T.f32, device=device)
    count = x.shape[0] * x.shape[2] * x.shape[3]
    bench(batch_norm)(krn.tensor(np.ascontiguousarray(x), device=device), y, T.f32(1.0 / count))
    data.check(y.numpy())
