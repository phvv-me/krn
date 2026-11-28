"""KernelBench level 1, the activations in NumPy, in float32."""

import numpy as np
from kbench import setup

ONE = np.float32(1)
FUNCTIONS = {
    "relu": lambda x: np.maximum(x, np.float32(0)),
    "leaky_relu": lambda x: np.where(x > 0, x, np.float32(0.01) * x),
    "sigmoid": lambda x: ONE / (ONE + np.exp(-x)),
    "tanh": np.tanh,
    "swish": lambda x: x / (ONE + np.exp(-x)),
    "selu": lambda x: (
        np.float32(1.0507009873554805) * np.where(x > 0, x, np.float32(1.6732632423543772) * (np.exp(x) - ONE))
    ),
    "hard_sigmoid": lambda x: np.minimum(np.maximum(x / np.float32(6) + np.float32(0.5), np.float32(0)), ONE),
    "softplus": lambda x: np.maximum(x, np.float32(0)) + np.log1p(np.exp(-np.abs(x))),
    "softsign": lambda x: x / (ONE + np.abs(x)),
    "elu": lambda x: np.where(x > 0, x, np.expm1(x)),
    "hardtanh": lambda x: np.clip(x, np.float32(-1), ONE),
}


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(FUNCTIONS[data.params["function"]])(x))
