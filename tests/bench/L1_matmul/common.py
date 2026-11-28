"""KernelBench level 1, the products of a matrix, in float64."""

import numpy as np


def reference(
    a: np.ndarray, b: np.ndarray | None = None, triangle: str = "", diagonal: bool = False, scalar: float = 0.0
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
