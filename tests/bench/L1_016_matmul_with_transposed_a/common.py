"""KernelBench level 1, problem 16: C = A.T @ B with A stored as (K, M), computed in float64."""

import numpy as np


def reference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The product of the transpose of a, accumulated in float64; a is (K, M) and b is (K, N)."""
    return np.matmul(a.T, b, dtype=np.float64)


def prepare(dtype, inputs):
    from tests.bench.common.py.product_panels import prepare as prepare_product

    a, b = inputs
    (left, right), packed, traffic = prepare_product(dtype, (a.T, b))
    return (left.T, right), packed, traffic
