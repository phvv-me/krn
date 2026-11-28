"""KernelBench-style 2:4 structured sparse product: C = prune_2_4(A) @ B, computed in float64 with NumPy.

The pruning keeps the two largest magnitudes of every four consecutive entries of a row, ties to the earlier entry,
and zeroes the other two. It is written here with NumPy, independently of krn and torch, so the oracle is the true
product of the pruned matrix up to the inputs' float16 values.
"""

import numpy as np


def prune_2_4(a: np.ndarray) -> np.ndarray:
    """A with each group of four consecutive entries of a row reduced to its two largest magnitudes."""
    groups = a.astype(np.float64).reshape(a.shape[0], -1, 4)
    keep = np.argsort(-np.abs(groups), axis=2, kind="stable")[:, :, :2]
    mask = np.zeros(groups.shape, dtype=bool)
    np.put_along_axis(mask, keep, True, axis=2)
    return np.where(mask, groups, 0.0).reshape(a.shape)


def reference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The product of the float16 operands, rounded to float16 first as the kernels read them, in float64."""
    a16, b16 = a.astype(np.float16), b.astype(np.float16)
    return np.matmul(prune_2_4(a16), b16.astype(np.float64))
