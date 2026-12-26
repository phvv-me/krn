"""KernelBench level 1, the normalizations in MLX: the folder's formula as one compiled graph, the root as
`mx.rsqrt` where the power is 2, and `mx.fast.layer_norm` for the layer normalization."""

from functools import partial

import mlx.core as mx
from kbench import setup
from kbench.mlx import hold, to_numpy


def normalize(
    x: mx.array,
    kind: str = "",
    axes: list[int] | None = None,
    groups: int = 0,
    center: bool = False,
    p: int = 2,
    mean: bool = True,
    eps: float = 0.0,
) -> mx.array:
    lines = x.reshape(x.shape[0], groups, -1) if groups else x
    over = (2,) if groups else tuple(axes or ())
    moved = lines - mx.mean(lines, axis=over, keepdims=True) if center else lines
    powered = mx.abs(moved) if p == 1 else moved * moved
    reduced = mx.mean(powered, axis=over, keepdims=True) if mean else mx.sum(powered, axis=over, keepdims=True)
    scaled = moved / (reduced + eps) if p == 1 else moved * mx.rsqrt(reduced + eps)
    return scaled.reshape(x.shape)


def layer_norm(x: mx.array) -> mx.array:
    return mx.fast.layer_norm(x.reshape(x.shape[0], -1), None, None, 1e-5).reshape(x.shape)


@setup
def check(data, bench):
    (x,) = data.inputs
    compiled = layer_norm if data.params["kind"] == "layer" else mx.compile(partial(normalize, **data.params))

    def run(held: mx.array) -> mx.array:
        out = compiled(held)
        mx.async_eval(out)
        return out

    data.check(to_numpy(bench(run)(hold(x))))
