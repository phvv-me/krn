from dataclasses import replace

import numpy as np
from kbench.plugin import NamedRefusal


def charge(data):
    """Two operations an entry of A and column of B, over A as it is stored, B and the output."""
    a, b = data.inputs
    moved = data.storage_bytes + b.nbytes + a.shape[0] * b.shape[1] * b.itemsize
    data.work = replace(data.work, flop=2 * data.input_nnz * b.shape[1], bytes=moved)


def need_halves(a):
    if a.dtype == np.float32:
        raise NamedRefusal("unsupported: cuSPARSELt keeps 2 of 4 entries in FP16 and BF16, and 1 of 2 in FP32")


def reference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a.astype(np.float64) @ b.astype(np.float64)


def whole_columns(b: np.ndarray) -> np.ndarray:
    """B with zero columns up to a multiple of the 8 that a sparse tensor core writes."""
    return np.pad(b, ((0, 0), (0, -b.shape[1] % 8)))
