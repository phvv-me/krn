"""The scans in MLX, along rows and of an int32 vector, whose sums wrap."""

from functools import partial

import mlx.core as mx
import numpy as np
from kbench import setup
from kbench.mlx import hold, to_numpy

from tests.bench.L1_scan.common import mixed


def wrapped(x: mx.array) -> mx.array:
    inclusive = mx.cumsum(x, axis=0)
    return mx.stack((inclusive, inclusive - x), axis=1)


SCANS = {
    "cumprod": lambda x: mx.cumprod(x, axis=1),
    "reverse": lambda x: mx.cumsum(x, axis=1, reverse=True),
    "exclusive": lambda x: mx.cumsum(x, axis=1, inclusive=False),
    "masked": lambda x, mask: mx.cumsum(mx.where(mask >= 0.5, x, 0.0), axis=1),
    "wrapped": wrapped,
}


def scanned(scan: str, *held: mx.array) -> mx.array:
    out = SCANS[scan](*held)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    scan = data.params["scan"]
    held = [mx.array(mixed(*data.inputs))] if scan == "wrapped" else [hold(v) for v in data.inputs]
    data.check(to_numpy(bench(partial(scanned, scan))(*held)).astype(np.float64))
