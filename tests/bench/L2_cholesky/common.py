"""Well conditioned positive definite matrices, their factors in float64, and the residual every version meets."""

import numpy as np

RESIDUAL = 1.0


def matrix(x):
    """X Xᵀ / k + I in float32, equal to its transpose bit by bit."""
    a = x @ np.swapaxes(x, -1, -2) / x.dtype.type(x.shape[-1])
    a = (a + np.swapaxes(a, -1, -2)) / 2
    a[..., np.arange(a.shape[-1]), np.arange(a.shape[-1])] += 1
    return a


def reference(x):
    return np.linalg.cholesky(matrix(x).astype(np.float64))


def check(data, factor):
    a = matrix(*data.inputs).astype(np.float64)
    if factor.shape != a.shape or factor.dtype != np.float32:
        raise ValueError(f"expected float32 factors of shape {a.shape}, got {factor.dtype} {factor.shape}")
    if np.triu(factor, 1).any():
        raise AssertionError("nonzero values above the diagonal")
    wide = factor.astype(np.float64)
    wide = a - wide @ np.swapaxes(wide, -1, -2)
    residual = np.linalg.norm(wide, axis=(-2, -1)) / np.linalg.norm(a, axis=(-2, -1))
    worst = residual.max() / (a.shape[-1] * np.finfo(np.float32).eps)
    if not worst <= RESIDUAL:
        raise AssertionError(f"the residual is {worst:.3g} n eps |A|, past {RESIDUAL}")
    data.check(factor)
