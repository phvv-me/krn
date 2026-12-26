"""One FP32 output contract across input dtypes and compressed layouts."""

from dataclasses import replace
from time import perf_counter_ns

import numpy as np


def reference(x, rows=slice(None)):
    full = x.astype(np.float64)
    return full[rows] @ full.T


def pack(data, upload):
    """Pad only the final BSR block row. Charge its bytes and setup time."""
    (x,) = data.inputs
    start = perf_counter_ns()
    if data.sparsity.startswith("bsr"):
        pad = -len(x) % int(data.sparsity[3:])
        if pad:
            x = np.pad(x, ((0, pad), (0, 0)))
    elapsed = perf_counter_ns() - start
    packed = upload(data, x)
    data.pack_ns += elapsed
    return packed


def charge(data):
    """Each column with p entries contributes p(p+1)/2 triangular multiply-adds."""
    (x,) = data.inputs
    counts = np.count_nonzero(x, axis=0)
    data.work = replace(data.work, flop=int(counts @ (counts + 1)), bytes=data.storage_bytes + 4 * len(x) ** 2)
    data.tolerance = replace(data.tolerance, rtol=0.0, atol=1e-5)


def check(data, result):
    m = len(data.inputs[0])
    size = m
    if data.sparsity.startswith("bsr"):
        size += -m % int(data.sparsity[3:])
    if result.shape != (size, size) or result.dtype != np.float32:
        raise ValueError("Expected a full FP32 Gram matrix including physical BSR padding")
    if not np.isfinite(result).all() or not np.array_equal(result, result.T):
        raise AssertionError("Expected a finite symmetric result")
    if result[m:].any():
        raise AssertionError("Nonzero product in row padding")
    data.check(result[:m, :m])
