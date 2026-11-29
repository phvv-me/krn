"""KernelBench level 1, the products of a matrix in krn as library calls: `lib.matmul` on device tensors, where the
dispatcher picks the route as a user's call does (cuBLASLt on an NVIDIA card, krn's own kernels elsewhere). Leading
axes of A are flattened into rows, a vector is a matrix of one column, a batch is one call a matrix, and a kept
triangle is the product with its other side zeroed by a kernel. A diagonal and a scalar hold no product: they are the
written kernels of `_krn.py`."""

import numpy as np
import pytest
from kbench import setup

import krn
from krn import Matrix, T, items, kernel, lib

TRIANGLES = {"upper": 1, "lower": -1}


@kernel
def keep(out: Matrix[T.f32], side: T.i64) -> None:
    """Zero the entries of `out` off the diagonal and off its `side`, 1 above and -1 below."""
    for r, c in items(out.shape[0], out.shape[1]):
        if (c - r) * side < 0:
            out[r, c] = 0.0


def triangle(a, b, out, side):
    lib.matmul(a, b, out=out)
    keep(out, side)


def batch(products):
    for a, b, out in products:
        lib.matmul(a, b, out=out)


@setup
def check(data, bench, device):
    a, *rest = data.inputs
    params = data.params
    if not rest or params.get("diagonal"):
        pytest.skip("unsupported: a scalar and a diagonal hold no product to call; `_krn.py` scales the elements")
    (b,) = rest
    if b.ndim == 3:
        products = [
            (
                krn.tensor(a[p], device=device),
                krn.tensor(b[p], device=device),
                krn.empty((a.shape[1], b.shape[2]), dtype=T.f32, device=device),
            )
            for p in range(a.shape[0])
        ]
        bench(batch)(products)
        data.check(np.stack([out.numpy() for *_, out in products]))
        return
    flat = krn.tensor(a.reshape(-1, a.shape[-1]), device=device)
    held = krn.tensor(b.reshape(b.shape[0], -1), device=device)
    out = krn.empty((flat.shape[0], held.shape[1]), dtype=T.f32, device=device)
    if side := TRIANGLES.get(params.get("triangle", "")):
        bench(triangle)(flat, held, out, side)
    else:
        bench(lib.matmul)(flat, held, out=out)
    data.check(out.numpy().reshape(*a.shape[:-1], -1))
