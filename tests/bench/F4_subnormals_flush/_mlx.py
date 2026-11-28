"""Feature folder F4 in MLX: positive and negative float32 values, subnormals among them, and each doubled, so a device
that flushes subnormals to zero shows it. The Apple GPU flushes them in float32 arithmetic, as torch's MPS rows show
too, so the doubled subnormals read zero and the exact check fails there."""

import mlx.core as mx
import numpy as np
from kbench import setup


def scale(positive: mx.array, negative: mx.array) -> mx.array:
    out = mx.stack([positive, positive * 2.0, negative, negative * 2.0], axis=1)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    positive, negative = (mx.array(codes.astype(np.uint32)).view(mx.float32) for codes in data.inputs)
    data.check(np.array(bench(scale)(positive, negative)))
