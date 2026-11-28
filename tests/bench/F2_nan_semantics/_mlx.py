"""Feature folder F2 in MLX: each float16 pattern, its absolute value and its negation, widened to float32. The folder
checks that a NaN stays a NaN, not its payload, and MLX's negation keeps a float16 NaN's sign."""

import mlx.core as mx
import numpy as np
from kbench import setup


def patterns(x: mx.array) -> mx.array:
    out = mx.stack([x.astype(mx.float32), mx.abs(x).astype(mx.float32), (-x).astype(mx.float32)], axis=1)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (codes,) = data.inputs
    data.check(np.array(bench(patterns)(mx.array(codes.astype(np.uint16)).view(mx.float16))))
