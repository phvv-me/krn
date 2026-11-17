"""KernelBench level 1, problem 36 in krn: each row of features is one reduction. The feature axis is moved last and
the tensor is viewed as rows by features, so each row of the matrix is one (batch, dim1, dim2) position."""

import numpy as np
from kbench import setup

import krn
from krn import Items, Matrix, T, items, kernel, math


@kernel
def rms_norm(x: Matrix[T.f32], y: Matrix[T.f32]) -> None:
    features = T.f32(x.shape[1])
    for r in items(x.shape[0]):
        total = T.f32(0)
        for c in range(x.shape[1]):
            total += x[r, c] * x[r, c]
        scale = 1.0 / math.sqrt(total / features + 1e-5)
        for c in range(x.shape[1]):
            y[r, c] = x[r, c] * scale


@setup
def check(data, bench, device):
    (x,) = data.inputs
    rows = np.ascontiguousarray(np.moveaxis(x, 1, -1)).reshape(-1, x.shape[1])
    y = krn.empty((rows.shape[0], rows.shape[1]), dtype=T.f32, device=device)
    bench(rms_norm)(krn.tensor(rows, device=device), y, launch=Items(rows.shape[0]))
    back = np.moveaxis(y.numpy().reshape(x.shape[0], x.shape[2], x.shape[3], x.shape[1]), -1, 1)
    data.check(np.ascontiguousarray(back))
