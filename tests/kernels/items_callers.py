"""The tuple `items(n, m)` loops of tests/integration/test_items.py, each a kernel of one call, so that a failure names
its loop. `mismatched` and `assigns_the_pair` are refused at capture, which the test checks by name."""

from krn import Matrix, Tensor, items, kernel
from krn import types as T


@kernel
def pairs(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    for b, c in items(x.shape[0], x.shape[1]):
        out[b, c] = x[b, c] * 2.0


@kernel
def transpose_last_two(x: Tensor[T.f32, T.L[3]], out: Tensor[T.f32, T.L[3]]) -> None:
    for a, b, c in items(x.shape[0], x.shape[1], x.shape[2]):
        out[a, c, b] = x[a, b, c]


@kernel
def mismatched(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    for b, c in items(x.shape[0]):
        out[b, c] = x[b, c]


@kernel
def assigns_the_pair(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    for b, c in items(x.shape[0], x.shape[1]):
        b = c
        out[b, c] = x[b, c]
