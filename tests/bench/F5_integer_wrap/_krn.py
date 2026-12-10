"""Correctness folder F5 in krn: each pattern's bytes read as two int8 operands, and the plain operators `+`, `-` and
`*` on int8 items, which wrap, checked on every pair against the wrapped Python integers of common.py."""

import numpy as np
from kbench import setup

import krn
from krn import Vector, items, kernel
from krn import types as T


@kernel
def wrap_ops(
    a: Vector[T.i8], b: Vector[T.i8], total: Vector[T.i8], difference: Vector[T.i8], product: Vector[T.i8]
) -> None:
    for i in items(a):
        total[i] = a[i] + b[i]
        difference[i] = a[i] - b[i]
        product[i] = a[i] * b[i]


@setup
def check(data, bench, device):
    with device:
        (codes,) = data.inputs
        pairs = codes.view(np.uint8).reshape(-1, 2)
        a, b = (krn.tensor(np.ascontiguousarray(pairs[:, byte]).view(np.int8), device=device) for byte in (1, 0))
        n = pairs.shape[0]
        total, difference, product = (krn.empty(n, dtype=T.i8, device=device) for _ in range(3))
        bench(wrap_ops)(a, b, total, difference, product)
        columns = [array.numpy().astype(np.float64) for array in (total, difference, product)]
        data.check(np.stack(columns, axis=1))
