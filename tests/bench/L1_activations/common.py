"""KernelBench level 1, the activations, each computed in float64."""

import numpy as np
from scipy.special import erf

from tests.bench.common.py.elementwise import prepare as prepare

SCALE, ALPHA = 1.0507009873554805, 1.6732632423543772
FUNCTIONS = {
    "relu": lambda v: np.maximum(v, 0.0),
    "leaky_relu": lambda v: np.where(v > 0.0, v, 0.01 * v),
    "sigmoid": lambda v: 1.0 / (1.0 + np.exp(-v)),
    "tanh": np.tanh,
    "swish": lambda v: v / (1.0 + np.exp(-v)),
    "selu": lambda v: SCALE * np.where(v > 0, v, ALPHA * (np.exp(v) - 1.0)),
    "hard_sigmoid": lambda v: np.minimum(np.maximum(v / 6.0 + 0.5, 0.0), 1.0),
    "softplus": lambda v: np.maximum(v, 0.0) + np.log1p(np.exp(-np.abs(v))),
    "softsign": lambda v: v / (1.0 + np.abs(v)),
    "elu": lambda v: np.where(v > 0, v, np.expm1(v)),
    "hardtanh": lambda v: np.clip(v, -1.0, 1.0),
    "gelu": lambda v: 0.5 * v * (1.0 + erf(v / np.sqrt(2.0))),
    "new_gelu": lambda v: 0.5 * v * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (v + 0.044715 * v**3))),
}


def reference(x: np.ndarray, function: str) -> np.ndarray:
    return FUNCTIONS[function](x.astype(np.float64))
