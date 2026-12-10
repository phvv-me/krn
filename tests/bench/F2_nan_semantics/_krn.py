"""Correctness folder F2 in krn: one item per float16 pattern, its value widened to float32 with `.to(T.f32)`, and its
absolute value and negation in float16, checked on every pattern against the closed form of common.py."""

import numpy as np
from kbench import setup

import krn
from krn import Vector, items, kernel
from krn import types as T


@kernel
def patterns(x: Vector[T.f16], value: Vector[T.f32], magnitude: Vector[T.f16], negated: Vector[T.f16]) -> None:
    for i in items(x):
        value[i] = x[i].to(T.f32)
        magnitude[i] = abs(x[i])
        negated[i] = -x[i]


@setup
def check(data, bench, device):
    with device:
        (codes,) = data.inputs
        n = codes.size
        value, magnitude, negated = (
            krn.empty(n, dtype=T.f32, device=device),
            krn.empty(n, dtype=T.f16, device=device),
            krn.empty(n, dtype=T.f16, device=device),
        )
        bench(patterns)(krn.tensor(codes.view(np.float16), device=device), value, magnitude, negated)
        columns = [array.numpy().astype(np.float64) for array in (value, magnitude, negated)]
        data.check(np.stack(columns, axis=1))
