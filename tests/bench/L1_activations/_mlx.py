"""KernelBench level 1, the activations in MLX: each function as its library call."""

from functools import partial

import mlx.core as mx
import mlx.nn as nn
from kbench import setup
from kbench.mlx import hold, to_numpy

FUNCTIONS = {
    "relu": lambda x: mx.maximum(x, 0.0),
    "leaky_relu": lambda x: mx.maximum(0.01 * x, x),
    "sigmoid": mx.sigmoid,
    "tanh": mx.tanh,
    "swish": nn.silu,
    "selu": nn.selu,
    "hard_sigmoid": lambda x: mx.clip(x / 6.0 + 0.5, 0.0, 1.0),
    "softplus": nn.softplus,
    "softsign": nn.softsign,
    "elu": partial(nn.elu, alpha=1.0),
    "hardtanh": partial(nn.hard_tanh, min_val=-1.0, max_val=1.0),
    "gelu": nn.gelu,
    "new_gelu": nn.gelu_approx,
}


def activation(function: str, x: mx.array) -> mx.array:
    out = FUNCTIONS[function](x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(to_numpy(bench(partial(activation, data.params["function"]))(hold(x))))
