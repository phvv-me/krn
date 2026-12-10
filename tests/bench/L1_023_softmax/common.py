"""KernelBench level 1, problem 23: the softmax over dimension 1, computed in float64 and returned in float32."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    """Row softmax in float64, 256 rows at a time so the temporaries stay near 0.8 GB at the kb size; the float32 result
    rounds each probability by at most 6e-8 relative, far below the tolerance."""
    out = np.empty(x.shape, np.float32)
    for lo in range(0, x.shape[0], 256):
        v = x[lo : lo + 256].astype(np.float64)
        e = np.exp(v - v.max(axis=1, keepdims=True))
        out[lo : lo + 256] = e / e.sum(axis=1, keepdims=True)
    return out


def prepare(dtype: str, inputs: tuple[np.ndarray, ...]):
    from tests.bench.axis_operations.common import prepare as prepare_axis

    return prepare_axis(dtype, inputs, function="softmax")
