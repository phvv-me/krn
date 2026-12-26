"""KernelBench level 1, the activations in krn: each function through `each`, the maps' family kernel."""

from kbench import setup

from krn import T, Tile, kernel, math
from tests.bench.common.py.elementwise import check_each

SCALE = 1.0507009873554805
ALPHA = 1.6732632423543772


@kernel
def leaky_relu[A: T.fp](v: A | Tile[A]) -> A | Tile[A]:
    return v if v > 0.0 else v * 0.01


@kernel
def swish[A: T.fp](v: A | Tile[A]) -> A | Tile[A]:
    return v * math.sigmoid(v)


@kernel
def selu[A: T.fp](v: A | Tile[A]) -> A | Tile[A]:
    return SCALE * v if v > 0.0 else SCALE * ALPHA * (math.exp(v) - 1.0)


@kernel
def hard_sigmoid[A: T.fp](v: A | Tile[A]) -> A | Tile[A]:
    return math.min(math.max(v / 6.0 + 0.5, 0.0), 1.0)


@kernel
def softsign[A: T.fp](v: A | Tile[A]) -> A | Tile[A]:
    return v / (1.0 + math.abs(v))


@kernel
def elu[A: T.fp](v: A | Tile[A]) -> A | Tile[A]:
    return v if v > 0.0 else math.exp(v) - 1.0


@kernel
def hardtanh[A: T.fp](v: A | Tile[A]) -> A | Tile[A]:
    return math.min(math.max(v, -1.0), 1.0)


FUNCTIONS = {
    "relu": math.relu,
    "leaky_relu": leaky_relu,
    "sigmoid": math.sigmoid,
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
    check_each(data, bench, device, FUNCTIONS[data.params["function"]])
