"""LayerNorm over the three trailing axes in Numba on the CPU, one sample per parallel iteration. The sum and the
centered sum of squares are taken over 1024-element chunks, each chunk summed in float32 and the chunk totals added in
order, so a sample of 4194304 elements keeps its statistics accurate; one sequential float32 sum would drift."""

import math

import numpy as np
from kbench import setup
from numba import njit, prange

CHUNK = 1024
ONE = np.float32(1.0)
EPS = np.float32(1e-5)


@njit
def _chunked_sum(v):
    total = np.float32(0.0)
    for lo in range(0, v.size, CHUNK):
        part = np.float32(0.0)
        for i in range(lo, min(lo + CHUNK, v.size)):
            part += v[i]
        total += part
    return total


@njit
def _chunked_squares(v, mean):
    total = np.float32(0.0)
    for lo in range(0, v.size, CHUNK):
        part = np.float32(0.0)
        for i in range(lo, min(lo + CHUNK, v.size)):
            d = v[i] - mean
            part += d * d
        total += part
    return total


@njit(parallel=True, fastmath=False)
def layernorm_kernel(x, y):
    n = np.float32(x.shape[1])
    for b in prange(x.shape[0]):
        mean = _chunked_sum(x[b]) / n
        scale = ONE / math.sqrt(_chunked_squares(x[b], mean) / n + EPS)
        for i in range(x.shape[1]):
            y[b, i] = (x[b, i] - mean) * scale


def layernorm(x):
    rows = x.reshape(x.shape[0], x.size // x.shape[0])
    y = np.empty_like(x)
    layernorm_kernel(rows, y.reshape(rows.shape))
    return y


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(layernorm)(x))
