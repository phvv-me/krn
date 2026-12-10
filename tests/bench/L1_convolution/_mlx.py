"""KernelBench level 1, the convolutions in MLX: `mx.conv<rank>d` and `mx.conv_transpose<rank>d`, channels last.
torch's weight, (out, in / groups, *kernel) forward and (in, out / groups, *kernel) transposed, is MLX's
(out, *kernel, in / groups). MLX's transposed convolutions take no groups, so a grouped one is one call a group."""

from functools import partial

import mlx.core as mx
import numpy as np
from kbench import setup
from kbench.mlx import hold, to_numpy

type Axes = int | list[int]


def conv(
    x: mx.array,
    w: mx.array,
    transposed: bool = False,
    stride: Axes = 1,
    padding: Axes = 0,
    dilation: Axes = 1,
    groups: int = 1,
    output_padding: Axes = 0,
    depthwise: bool = False,
) -> mx.array:
    function = getattr(mx, f"conv{'_transpose' if transposed else ''}{x.ndim - 2}d")
    groups = x.shape[-1] if depthwise else groups
    if transposed:
        inputs, outputs = x.shape[-1] // groups, w.shape[0] // groups
        parts = [
            function(
                x[..., g * inputs : (g + 1) * inputs],
                w[g * outputs : (g + 1) * outputs],
                stride=stride,
                padding=padding,
                dilation=dilation,
                output_padding=output_padding,
            )
            for g in range(groups)
        ]
        out = parts[0] if groups == 1 else mx.concatenate(parts, axis=-1)
    else:
        out = function(x, w, stride=stride, padding=padding, dilation=dilation, groups=groups)
    mx.async_eval(out)
    return out


def _weight(w: np.ndarray, groups: int) -> np.ndarray:
    """torch's transposed weight (in, out / groups, *kernel) as MLX's (out, *kernel, in / groups), group by group."""
    cin, per_group, *kernel = w.shape
    grouped = np.moveaxis(w.reshape(groups, cin // groups, per_group, *kernel), 1, -1)
    return grouped.reshape(groups * per_group, *kernel, cin // groups)


@setup
def check(data, bench):
    x, w = data.inputs
    params = data.params
    weight = _weight(w, params.get("groups", 1)) if params.get("transposed") else np.moveaxis(w, 1, -1)
    out = bench(partial(conv, **params))(hold(np.moveaxis(x, 1, -1)), hold(weight))
    data.check(np.moveaxis(to_numpy(out), -1, 1))
