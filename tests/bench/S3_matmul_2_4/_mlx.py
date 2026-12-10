import mlx.core as mx
import numpy as np
from kbench import setup

from tests.bench.S3_matmul_2_4.common import prune_2_4


def matmul(a: mx.array, b: mx.array) -> mx.array:
    out = a @ b
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    a, b = data.inputs
    dtype = getattr(mx, a.dtype.name)
    left = mx.array(prune_2_4(a).astype(np.float32)).astype(dtype)
    right = mx.array(b.astype(np.float32)).astype(dtype)
    mx.eval(left, right)
    out = bench(matmul)(left, right)
    data.check(np.array(out.astype(mx.float32)))
