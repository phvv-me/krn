"""KernelBench level 1, problem 36 in MLX: RMS normalization over the feature axis, x over the root of its mean square
plus 1e-5, as torch writes it (`mx.fast.rms_norm` normalizes the last axis, not the feature axis)."""

import mlx.core as mx
import numpy as np
from kbench import setup


@mx.compile
def _rms_norm(x: mx.array) -> mx.array:
    return x * mx.rsqrt(mx.mean(x * x, axis=1, keepdims=True) + 1e-5)


def rms_norm(x: mx.array) -> mx.array:
    out = _rms_norm(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(rms_norm)(mx.array(x))))
