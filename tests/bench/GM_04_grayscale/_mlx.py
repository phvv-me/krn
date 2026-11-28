"""GPU MODE problem 4 in MLX: each pixel's grayscale as its RGB row times the luma weights, one matrix product. The
weights are placed once, outside the timed call."""

import mlx.core as mx
import numpy as np
from kbench import setup


def grayscale(rgb: mx.array, weights: mx.array) -> mx.array:
    out = rgb @ weights
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (rgb,) = data.inputs
    weights = mx.array([0.299, 0.587, 0.114], dtype=mx.float32)
    data.check(np.array(bench(grayscale)(mx.array(rgb), weights)))
