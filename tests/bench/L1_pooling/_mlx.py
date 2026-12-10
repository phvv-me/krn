"""KernelBench level 1, the poolings in MLX: the layers `nn.MaxPool<rank>d` and `nn.AvgPool<rank>d`, channels last.
They take no dilation, so MLX has no version of a dilated window."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from kbench import setup
from kbench.mlx import hold, to_numpy


@setup
def check(data, bench):
    (x,) = data.inputs
    params = data.params
    if params.get("dilation", 1) != 1:
        pytest.skip("unsupported: MLX's pooling layers take no dilation")
    layer = getattr(nn, f"{'Max' if params['kind'] == 'max' else 'Avg'}Pool{x.ndim - 2}d")(
        params["kernel"], params["stride"], params.get("padding", 0)
    )

    def pool(held: mx.array) -> mx.array:
        out = layer(held)
        mx.async_eval(out)
        return out

    data.check(np.moveaxis(to_numpy(bench(pool)(hold(np.moveaxis(x, 1, -1)))), -1, 1))
