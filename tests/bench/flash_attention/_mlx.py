import math

import mlx.core as mx
import numpy as np
from kbench import setup


def attention(q, k, v):
    out = mx.fast.scaled_dot_product_attention(q, k, v, scale=1 / math.sqrt(q.shape[-1]))
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    dtype = getattr(mx, data.inputs[0].dtype.name)
    q, k, v = (mx.array(x.transpose(1, 2, 0, 3).astype(np.float32)).astype(dtype) for x in data.inputs)
    mx.eval(q, k, v)
    out = bench(attention)(q, k, v)
    data.check(np.array(out.astype(mx.float32)).transpose(2, 0, 1, 3))
