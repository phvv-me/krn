"""KernelBench level 1, the scans along rows in MLX."""

import mlx.core as mx
from kbench import setup
from kbench.mlx import hold, to_numpy


def cumprod_rows(x: mx.array) -> mx.array:
    out = mx.cumprod(x, axis=1)
    mx.async_eval(out)
    return out


def cumsum_reverse(x: mx.array) -> mx.array:
    out = mx.cumsum(x, axis=1, reverse=True)
    mx.async_eval(out)
    return out


def cumsum_exclusive(x: mx.array) -> mx.array:
    out = mx.cumsum(x, axis=1, inclusive=False)
    mx.async_eval(out)
    return out


def masked_cumsum(x: mx.array, mask: mx.array) -> mx.array:
    out = mx.cumsum(mx.where(mask >= 0.5, x, 0.0), axis=1)
    mx.async_eval(out)
    return out


VERSIONS = {
    "L1_090_cumprod": cumprod_rows,
    "L1_091_cumsum_reverse": cumsum_reverse,
    "L1_092_cumsum_exclusive": cumsum_exclusive,
    "L1_093_masked_cumsum": masked_cumsum,
}


@setup
def check(data, bench):
    data.check(to_numpy(bench(VERSIONS[data.problem])(*map(hold, data.inputs))))
