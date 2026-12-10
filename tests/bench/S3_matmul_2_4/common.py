"""KernelBench-style 2:4 structured sparse product: C = prune_2_4(A) @ B, computed in float64 with NumPy.

The pruning keeps the two largest magnitudes of every four consecutive entries of a row, ties to the earlier entry,
and zeroes the other two. It is written here with NumPy, independently of krn and torch, so the oracle is the true
product of the pruned matrix of the supplied operands.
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
    """Accumulate the pruned product in float64 from the rounded values of the selected format."""
    return prune_2_4(a) @ b.astype(np.float64)


def pad_tiles(a, b, rows, reduction, columns):
    """Zero-pad only dimensions that leave a partial hardware tile."""
    m, k = a.shape
    n = b.shape[1]
    dm, dk, dn = -m % rows, -k % reduction, -n % columns
    left = np.pad(a, ((0, dm), (0, dk))) if dm or dk else a
    right = np.pad(b, ((0, dk), (0, dn))) if dk or dn else b
    return left, right


def prepare(dtype, inputs):
    from tests.bench.common.py.block_operands import prepare_decoded

    a, b = inputs
    return prepare_decoded(dtype, inputs, a.shape[0] * b.shape[1])
