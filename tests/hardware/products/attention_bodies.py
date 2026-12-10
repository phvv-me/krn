"""Times the fused body of lib.attention against its stacked products on the CPU at L1_097's shapes, each body
called directly, with the larger difference against NumPy's float64 attention. argv: the dtype names to time."""

import logging
import sys
import time

import ml_dtypes
import numpy as np

import krn
from krn import T
from krn.lib.attention import _output, attended, products

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("bodies")
NUMPY = {"f32": np.float32, "f16": np.float16, "bf16": ml_dtypes.bfloat16}


def reference(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(q.shape[-1])
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return (weights / weights.sum(axis=-1, keepdims=True)) @ v


device = next(device for device in krn.devices() if device.kind == "cpu")
rng = np.random.default_rng(0)
with device, krn.configure(**{"cache.disk": False}):
    for name in sys.argv[1:]:
        for batch, heads, seq, emb in ((32, 32, 1, 1024), (32, 32, 10, 1024), (32, 32, 100, 1024)):
            arrays = [rng.uniform(-1, 1, (batch, heads, seq, emb)).astype(NUMPY[name]) for _ in range(3)]
            q, k, v = (krn.tensor(each, dtype=getattr(T, name)) for each in arrays)
            expected = reference(*(each.astype(np.float64) for each in arrays))
            times = {}
            for label, body in (("fused", attended.portable), ("products", products)):
                out = _output(q, k, v)
                body(q, k, v, out, False)
                device.sync()
                best = float("inf")
                for _ in range(3 if seq < 100 else 1):
                    start = time.perf_counter()
                    body(q, k, v, out, False)
                    device.sync()
                    best = min(best, time.perf_counter() - start)
                error = np.abs(out.numpy().astype(np.float64) - expected).max()
                times[label] = f"{best * 1e3:.2f} ms (error {error:.2e})"
            log.info("%s b %d h %d s %d e %d: %s", name, batch, heads, seq, emb, times)
