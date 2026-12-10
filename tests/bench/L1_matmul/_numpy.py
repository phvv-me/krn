"""KernelBench level 1, the products of a matrix in NumPy: `np.matmul`, a broadcast for a diagonal or a scalar, and
`np.triu` or `np.tril` over the product."""

import numpy as np
from kbench import setup

from tests.bench.L1_matmul.common import product_call


def product(
    a: np.ndarray, b: np.ndarray | None = None, triangle: str = "", diagonal: bool = False, scalar: float = 0.0
) -> np.ndarray:
    if b is None:
        return a * np.float32(scalar)
    if diagonal:
        return a[:, None] * b
    out = np.matmul(a, b)
    if b.ndim == 1:
        return out[:, None]
    return {"upper": np.triu, "lower": np.tril}[triangle](out) if triangle else out


@setup
def check(data, bench):
    data.check(bench(product_call(product, data.params))(*data.inputs))
