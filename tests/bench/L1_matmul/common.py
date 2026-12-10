"""KernelBench level 1, the products of a matrix, in float64."""

from functools import partial
from math import prod

import numpy as np


def product_call(fn, params):
    """Bind the operation's arguments after the input generator has applied symmetry."""
    return partial(fn, **{name: value for name, value in params.items() if name != "symmetric"})


def matrix_shapes(left, right):
    """Fold the left batch axes into rows and represent a right-hand vector as one column."""
    columns = prod(right[1:])
    return (prod(left[:-1]), left[-1]), (right[0], columns), (*left[:-1], columns)


def reference(
    a: np.ndarray,
    b: np.ndarray | None = None,
    triangle: str = "",
    diagonal: bool = False,
    scalar: float = 0.0,
    symmetric: bool = False,
) -> np.ndarray:
    wide = a.astype(np.float64)
    if b is None:
        return wide * scalar
    if diagonal:
        return wide[:, None] * b.astype(np.float64)
    out = np.matmul(wide, b.astype(np.float64))
    if b.ndim == 1:
        return out[:, None]
    return {"upper": np.triu, "lower": np.tril}[triangle](out) if triangle else out


def prepare(dtype, inputs, *, triangle="", diagonal=False, scalar=0.0, symmetric=False):
    from tests.bench.common.py.block_operands import prepare_decoded
    from tests.bench.common.py.product_panels import prepare as panels

    a, *rest = inputs
    if not rest or diagonal:
        return prepare_decoded(dtype, inputs, inputs[-1].size)
    (b,) = rest
    if b.ndim == 3:
        if not b.shape[0]:
            return (a, b), (), 0
        pairs = [panels(dtype, pair) for pair in zip(a, b, strict=True)]
        left, right = zip(*(decoded for decoded, _, _ in pairs), strict=True)
        return (np.stack(left), np.stack(right)), tuple(packed for _, packed, _ in pairs), sum(n for _, _, n in pairs)
    left_shape, right_shape, _ = matrix_shapes(a.shape, b.shape)
    left, right = a.reshape(left_shape), b.reshape(right_shape)
    (left, right), packed, traffic = panels(dtype, (left, right))
    if symmetric:
        # Both halves read the same quantized coefficient, even when their panel scales differ.
        for matrix in (left, right):
            for row in range(matrix.shape[0]):
                matrix[row, row + 1 :] = matrix[row + 1 :, row]
    return (left.reshape(a.shape), right.reshape(b.shape)), packed, traffic
