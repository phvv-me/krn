"""KernelBench level 1, the convolutions in MLX: `mx.conv<rank>d` and `mx.conv_transpose<rank>d`, channels last.
torch's weight, (out, in, *kernel) forward and (in, out, *kernel) transposed, is MLX's (out, *kernel, in)."""

from functools import partial

import mlx.core as mx
import numpy as np
from kbench import setup


def conv(
    x: mx.array, w: mx.array, transposed: bool = False, padding: int | list[int] = 0, dilation: int | list[int] = 1
) -> mx.array:
    function = getattr(mx, f"conv{'_transpose' if transposed else ''}{x.ndim - 2}d")
    out = function(x, w, padding=padding, dilation=dilation)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    x, w = data.inputs
    weight = np.moveaxis(w, 0 if data.params.get("transposed") else 1, -1)
    out = bench(partial(conv, **data.params))(mx.array(np.moveaxis(x, 1, -1)), mx.array(weight))
    data.check(np.moveaxis(np.array(out), -1, 1))
