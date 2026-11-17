"""Correctness folder F5 (division) in krn: the int8 operators `//` and `%` (Python's floor semantics) on every pattern
that is not a refusal. The device runs only those pairs; a refused pattern (a zero divisor, or the signed minimum over
-1) is NaN in the output, as in common.py, because the device is not asked to run it: each refusal is an integration
case."""

import numpy as np
from kbench import setup

import krn
from krn import Vector, items, kernel
from krn import types as T


@kernel
def divide(a: Vector[T.i8], b: Vector[T.i8], quotient: Vector[T.i8], remainder: Vector[T.i8]) -> None:
    for i in items(a.shape[0]):
        quotient[i] = a[i] // b[i]
        remainder[i] = a[i] % b[i]


@setup
def check(data, device):
    (codes,) = data.inputs
    pairs = codes.view(np.uint8).reshape(-1, 2)
    a = np.ascontiguousarray(pairs[:, 1]).view(np.int8)
    b = np.ascontiguousarray(pairs[:, 0]).view(np.int8)
    runs = (b != 0) & ~((a == -128) & (b == -1))
    n = int(runs.sum())
    quotient, remainder = krn.empty(n, dtype=T.i8, device=device), krn.empty(n, dtype=T.i8, device=device)
    divide[device](krn.tensor(a[runs], device=device), krn.tensor(b[runs], device=device), quotient, remainder)
    out = np.full((codes.size, 2), np.nan)
    out[runs, 0] = quotient.numpy()
    out[runs, 1] = remainder.numpy()
    data.check(out)
