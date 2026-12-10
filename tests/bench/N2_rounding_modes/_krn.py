"""Correctness folder N2 in krn: each float16 pattern widened to float32 with `.to(T.f32)`, then floor, ceil, trunc,
round (ties to even) and round_away, each checked on every pattern against the rationals of common.py."""

import numpy as np
from kbench import setup

import krn
from krn import Vector, items, kernel, math
from krn import types as T


@kernel
def rounded(
    x: Vector[T.f16],
    down: Vector[T.f32],
    up: Vector[T.f32],
    toward_zero: Vector[T.f32],
    even: Vector[T.f32],
    away: Vector[T.f32],
) -> None:
    for i in items(x):
        v = x[i].to(T.f32)
        down[i] = math.floor(v)
        up[i] = math.ceil(v)
        toward_zero[i] = math.trunc(v)
        even[i] = round(v)
        away[i] = math.round_away(v)


@setup
def check(data, bench, device):
    with device:
        (codes,) = data.inputs
        n = codes.size
        x = krn.tensor(codes.view(np.float16), device=device)
        outs = [krn.empty(n, dtype=T.f32, device=device) for _ in range(5)]
        bench(rounded)(x, *outs)
        data.check(np.stack([out.numpy().astype(np.float64) for out in outs], axis=1))
