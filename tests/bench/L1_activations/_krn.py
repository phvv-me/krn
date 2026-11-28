"""KernelBench level 1, the activations in krn: each function through `each`, the maps' family kernel."""

from kbench import setup

import krn
from krn import T, kernel, math
from krn.lib.maps import each

SCALE = 1.0507009873554805
ALPHA = 1.6732632423543772


@kernel
def leaky_relu(v):
    return v if v > 0.0 else v * 0.01


@kernel
def sigmoid(v):
    return math.sigmoid(v)


@kernel
def swish(v):
    return v * math.sigmoid(v)


@kernel
def selu(v):
    return SCALE * v if v > 0.0 else SCALE * ALPHA * (math.exp(v) - 1.0)


@kernel
def hard_sigmoid(v):
    return min(max(v / 6.0 + 0.5, 0.0), 1.0)


@kernel
def softsign(v):
    return v / (1.0 + abs(v))


@kernel
def elu(v):
    return v if v > 0.0 else math.exp(v) - 1.0


@kernel
def hardtanh(v):
    return min(max(v, -1.0), 1.0)


FUNCTIONS = {
    "relu": math.relu,
    "leaky_relu": leaky_relu,
    "sigmoid": sigmoid,
    "tanh": math.tanh,
    "swish": swish,
    "selu": selu,
    "hard_sigmoid": hard_sigmoid,
    "softplus": math.softplus,
    "softsign": softsign,
    "elu": elu,
    "hardtanh": hardtanh,
}


@setup
def check(data, bench, device):
    (x,) = data.inputs
    held = krn.tensor(x, device=device).reshape(-1)
    y = krn.empty(held.shape, dtype=held.dtype, device=device)
    bench(each[device])(held, y, fn=FUNCTIONS[data.params["function"]], acc=T.f32)
    data.check(y.numpy().reshape(x.shape))
