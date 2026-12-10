"""Correctness folder N2 (directed arithmetic) in krn: each float32 pair through `math.add` and `math.mul` in the 3
directed modes (`T.rd`, `T.ru`, `T.rz`), one row per pair, checked exactly against the rationals of common.py. The
rounding is the composed route on apple_m4 and neon, which math-routes verified against Fraction; NVIDIA's libdevice
rows are the card round."""

import numpy as np
from kbench import setup

import krn
from krn import Matrix, Vector, items, kernel, math
from krn import types as T


@kernel
def directed(a: Vector[T.f32], b: Vector[T.f32], out: Matrix[T.f32]) -> None:
    for i in items(a):
        out[i, 0] = math.add(a[i], b[i], T.rd)
        out[i, 1] = math.add(a[i], b[i], T.ru)
        out[i, 2] = math.add(a[i], b[i], T.rz)
        out[i, 3] = math.mul(a[i], b[i], T.rd)
        out[i, 4] = math.mul(a[i], b[i], T.ru)
        out[i, 5] = math.mul(a[i], b[i], T.rz)


@setup
def check(data, bench, device):
    with device:
        a, b = data.inputs
        left, right = krn.tensor(a, device=device), krn.tensor(b, device=device)
        out = krn.empty((a.size, 6), dtype=T.f32, device=device)
        bench(directed)(left, right, out)
        data.check(out.numpy().astype(np.float64).reshape(a.size, 6))
