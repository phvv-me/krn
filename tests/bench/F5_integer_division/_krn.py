"""Correctness folder F5 (division) in krn: the int8 operators `//` and `%` (Python's floor semantics) on every pair.
A refused pattern (a zero divisor, or the signed minimum over -1) is divided by one, so that no lane faults, and its row
is NaN, as in common.py; each refusal is an integration case."""

import numpy as np
from kbench import setup

import krn
from krn import Matrix, Vector, items, kernel, math
from krn import types as T
from krn.math import where


@kernel
def divide(a: Vector[T.i8], b: Vector[T.i8], out: Matrix[T.f32]) -> None:
    for i in items(a):
        refused = (b[i] == 0) | ((a[i] == -128) & (b[i] == -1))
        divisor = where(refused, 1, b[i])
        out[i, 0] = where(refused, math.nan, (a[i] // divisor).to(T.f32))
        out[i, 1] = where(refused, math.nan, (a[i] % divisor).to(T.f32))


@setup
def check(data, bench, device):
    with device:
        (codes,) = data.inputs
        pairs = codes.view(np.uint8).reshape(-1, 2)
        a, b = (krn.tensor(np.ascontiguousarray(pairs[:, byte]).view(np.int8), device=device) for byte in (1, 0))
        out = krn.empty((codes.size, 2), dtype=T.f32, device=device)
        bench(divide)(a, b, out)
        data.check(out.numpy().astype(np.float64))
