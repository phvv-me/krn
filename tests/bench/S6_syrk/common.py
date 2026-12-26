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
    if data.structure.startswith("bsr"):
        pad = -len(x) % int(data.structure[3:])
        if pad:
            x = np.pad(x, ((0, pad), (0, 0)))
    elapsed = perf_counter_ns() - start
    packed = upload(data, x)
    data.pack_ns += elapsed
    return packed


def charge(data):
    """Each column with p entries contributes p(p+1)/2 triangular multiply-adds. A symmetric result writes one half,
    and its dense X has four entries for one of the compressed rows, so its sums and their rounding are four times
    theirs: cuBLAS, Triton and krn all land 1.9e-5 away in FP16 on an RTX 3090."""
    (x,) = data.inputs
    m, counts = len(x), np.count_nonzero(x, axis=0)
    halved = data.structure == "symmetric"
    written = 2 * m * (m + 1) if halved else 4 * m * m
    data.work = replace(data.work, flop=int(counts @ (counts + 1)), bytes=data.storage_bytes + written)
    data.tolerance = replace(data.tolerance, rtol=0.0, atol=4e-5 if halved else 1e-5)


def check(data, result):
    m = len(data.inputs[0])
    size = m
    if data.structure.startswith("bsr"):
        size += -m % int(data.structure[3:])
    if result.shape != (size, size) or result.dtype != np.float32:
        raise ValueError("Expected a full FP32 Gram matrix including physical BSR padding")
    if data.structure == "symmetric":
        result = np.tril(result) + np.tril(result, -1).T
    if not np.isfinite(result).all() or not np.array_equal(result, result.T):
        raise AssertionError("Expected a finite symmetric result")
    if result[m:].any():
        raise AssertionError("Nonzero product in row padding")
    data.check(result[:m, :m])
