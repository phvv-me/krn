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
    for i in items(a.shape[0]):
        total[i] = a[i] + b[i]
        difference[i] = a[i] - b[i]
        product[i] = a[i] * b[i]


@setup
def check(data, device):
    (codes,) = data.inputs
    pairs = codes.view(np.uint8).reshape(-1, 2)
    a = np.ascontiguousarray(pairs[:, 1]).view(np.int8)
    b = np.ascontiguousarray(pairs[:, 0]).view(np.int8)
    n = a.size
    total, difference, product = (krn.empty(n, dtype=T.i8, device=device) for _ in range(3))
    wrap_ops[device](krn.tensor(a, device=device), krn.tensor(b, device=device), total, difference, product)
    columns = [array.numpy().astype(np.float64) for array in (total, difference, product)]
    data.check(np.stack(columns, axis=1))
