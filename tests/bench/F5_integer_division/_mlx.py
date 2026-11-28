"""Feature folder F5 (division) in MLX: the floor quotient of int8 pairs by `mx.floor_divide` and the
remainder from it as a - q b, which wraps back into range, so one division serves both, in one compiled kernel. A
refused pair (a zero divisor, or the signed minimum over -1) is divided by one and its row is NaN."""

import mlx.core as mx
import numpy as np
from kbench import setup

COLUMNS = mx.arange(2)  # the quotient's column, then the remainder's


@mx.compile
def _divide(a: mx.array, b: mx.array) -> mx.array:
    refused = (b == 0) | ((a == -128) & (b == -1))
    divisor = mx.where(refused, mx.array(1, dtype=mx.int8), b)
    quotient = mx.floor_divide(a, divisor)
    remainder = a - quotient * divisor
    pairs = mx.where(COLUMNS == 0, quotient[:, None], remainder[:, None]).astype(mx.float32)
    return mx.where(refused[:, None], mx.nan, pairs)


def divide(a: mx.array, b: mx.array) -> mx.array:
    out = _divide(a, b)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (codes,) = data.inputs
    pairs = codes.view(np.uint8).reshape(-1, 2)
    a, b = (mx.array(np.ascontiguousarray(pairs[:, byte]).view(np.int8)) for byte in (1, 0))
    data.check(np.array(bench(divide)(a, b)))
