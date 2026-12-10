"""The linear cross entropy folder's product at a few tokens, in its two shapes, on every GPU krn lists: the logits as
tokens by classes (`embeddings @ classifier.T`, the folder's call) and as classes by tokens (`classifier @
embeddings.T`, the matrix-vector form a library may serve with another kernel), each into float32 and into the operands'
type. On the GH200 cuBLASLt took 0.27 ms for one token's product into float32 against 0.13 ms to read the classifier,
and torch_compile's whole loss 0.19 (December 7). Each line names the body `explain_matmul` chose.

argv: token counts. Run from a tree's root with `PYTHONPATH=src:.`.
"""

import itertools
import logging
import statistics
import sys
import time
from collections.abc import Sequence

import ml_dtypes
import numpy as np

import krn
from krn import lib
from krn import types as T

log = logging.getLogger("gemv_shapes")
DIM, CLASSES = 2048, 128256
TYPES = (ml_dtypes.bfloat16, np.float16, np.float32)


def milliseconds(call, device: krn.Device) -> float:
    call()
    device.sync()
    times = []
    for _ in range(9):
        start = time.perf_counter()
        call()
        device.sync()
        times.append(time.perf_counter() - start)
    return 1e3 * statistics.median(times)


def shapes(device: krn.Device, embeddings: krn.Tensor, classifier: krn.Tensor, kind: np.dtype) -> None:
    """Log both shapes of one product, into float32 and into the operands' type `kind`."""
    tokens = embeddings.shape[0]
    floor = CLASSES * DIM * kind.itemsize / device.adapter.peak.memory_bandwidth_gbs / 1e6
    forms = {
        "tokens by classes": (embeddings, classifier.T, (tokens, CLASSES)),
        "classes by tokens": (classifier, embeddings.T, (CLASSES, tokens)),
    }
    for into, (shape, (left, right, size)) in itertools.product(("float32", kind.name), forms.items()):
        out = krn.empty(size, dtype=T.f32 if into == "float32" else classifier.dtype, device=device)
        took = milliseconds(lambda left=left, right=right, out=out: lib.matmul(left, right, out=out), device)
        body = lib.explain_matmul(left, right, out=out).algorithm
        log.info(
            "%s %s tokens=%d into %s, %s: %.3f ms (read floor %.3f), %s",
            device.adapter.name,
            kind.name,
            tokens,
            into,
            shape,
            took,
            floor,
            body,
        )


def main(counts: Sequence[int]) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rng = np.random.default_rng(0)
    for device, kind in itertools.product((d for d in krn.devices() if d.kind == "gpu"), TYPES):
        with device:
            classifier = krn.tensor((rng.standard_normal((CLASSES, DIM)) / 64).astype(kind), device=device)
            for tokens in counts:
                embeddings = krn.tensor(rng.standard_normal((tokens, DIM)).astype(kind), device=device)
                shapes(device, embeddings, classifier, np.dtype(kind))


if __name__ == "__main__":
    main([int(n) for n in sys.argv[1:]])
