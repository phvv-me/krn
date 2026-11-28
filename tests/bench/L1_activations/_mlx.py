"""KernelBench level 1, the activations in MLX: each function as its library call."""

from functools import partial

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from kbench import setup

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
}


def activation(function: str, x: mx.array) -> mx.array:
    out = FUNCTIONS[function](x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(partial(activation, data.params["function"]))(mx.array(x))))
