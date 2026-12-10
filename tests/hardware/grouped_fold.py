"""A sum over a long middle axis on each CPU device: the bits of the result and the least time of a call.

A thread of a place without a group folds more than 4,096 rounds in groups of 64 blocks of 64, and a ragged last
block is the case `tail-block` and `tail-group` rewrite, so the digest printed in two trees says whether the order
of the sum moved and the time what the rewrite is worth. The disk cache is off, so each tree compiles its own code.

argv: the shapes, as BATCHxDIM1xDIM2, each with an optional `:f16`.
"""

import hashlib
import logging
import sys
import time

import numpy as np

import krn
from krn import Matrix, T, Tensor, items, kernel

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("grouped-fold")
krn.configure(**{"cache.disk": False})
rng = np.random.default_rng(7)


@kernel
def sum_over_dim1[E: T.fp](x: Tensor[E, T.L[3]], y: Matrix[E]) -> None:
    for b, j in items(y):
        y[b, j] = x[b, :, j].to(T.f32).sum().to(y.dtype)


def timed(x: krn.Tensor, y: krn.Tensor) -> int:
    began = time.perf_counter_ns()
    sum_over_dim1(x, y)
    y.numpy()
    return time.perf_counter_ns() - began


for device in (each for each in krn.devices() if each.kind == "cpu"):
    for spec in sys.argv[1:]:
        shape_text, _, kind = spec.partition(":")
        values = rng.standard_normal(tuple(map(int, shape_text.split("x")))).astype(np.float32)
        x = krn.tensor(values.astype(np.float16) if kind == "f16" else values, device=device)
        y = krn.empty((x.shape[0], x.shape[2]), dtype=x.dtype, device=device)
        sum_over_dim1(x, y)
        result = y.numpy()
        reference = x.numpy().astype(np.float64).sum(axis=1)
        error = float(np.abs(result.astype(np.float64) - reference).max() / np.abs(reference).max())
        least = min(timed(x, y) for _ in range(20))
        digest = hashlib.sha256(result.tobytes()).hexdigest()[:16]
        cell = f"{device.kind} {shape_text} {kind or 'f32'}"
        log.info("%s: %s, %.1f us, relative error %.2e", cell, digest, least / 1e3, error)
