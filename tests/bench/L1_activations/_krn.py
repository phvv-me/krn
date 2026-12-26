"""KernelBench level 1, the activations in krn: each function through `each`, the maps' family kernel.

The exact GELU is a kernel of its own on tiles of `TILE` a block: `exact_gelu` computes 0.5 x (1 + erf(x / sqrt 2)), the
formula of torch and CuPy, in the accumulator type `acc` (f32 here) and rounds once to the element type, and an 8-bit
float reads `math.gelu` from its table. Either body is one expression of the tile's loads, so each lane moves 16 bytes
of a row with one vector load and one vector store; a tile named by an assignment would move one element at a time.

The constant 0.7978845608028654 is sqrt(2 / pi). `new_gelu` takes the precise tanh: the approximate one is an NVIDIA
instruction thousands of ulp from the value near zero, outside the agreement bound of the problem."""

from kbench import setup

import krn
from krn import Matrix, T, Tile, Tiles, block, kernel, math
from tests.bench.common.py.elementwise import check_each, check_packed

SCALE = 1.0507009873554805
ALPHA = 1.6732632423543772
ROWS = 4
COLUMNS = 1024
TILE = (ROWS, COLUMNS)
SQRT_HALF = 0.7071067811865476
ACC = T.f32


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


@kernel
def new_gelu[A: T.fp](v: A | Tile[A]) -> A | Tile[A]:
    return 0.5 * v * (1.0 + math.tanh(0.7978845608028654 * (v + 0.044715 * v * v * v), method="precise"))


@kernel
def exact_gelu[E: T.fp, A: T.fp](v: Tile[E], acc: type[A]) -> Tile[E]:
    return (0.5 * v.to(acc) * (1 + math.erf(v.to(acc) * SQRT_HALF))).to(v.dtype)


@exact_gelu.on
def _[F: (T.f8e3m4, T.f8e4m3fn, T.f8e4m3fnuz, T.f8e5m2, T.f8e5m2fnuz), A: T.fp](v: Tile[F], acc: type[A]) -> Tile[F]:
    """An 8-bit float reads `math.gelu` from its table of every code: the function held in the type."""
    return math.gelu(v)


@kernel
def gelu[E: T.fp, A: T.fp](x: Matrix[E], y: Matrix[E], acc: type[A]) -> None:
    rows, cols = block.tile(ROWS, COLUMNS)
    y[rows, cols] = exact_gelu(x[rows, cols], acc)


def check_gelu(data, bench, device):
    if data.encoded:
        check_packed(data, bench, device, math.gelu)
        return
    (x,) = data.inputs
    held = krn.tensor(x, device=device)
    y = krn.empty(x.shape, dtype=held.dtype, device=device)
    bench(gelu)(held, y, launch=Tiles(y.shape, TILE), acc=ACC)
    data.check(y.numpy())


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
    "new_gelu": new_gelu,
}


@setup
def check(data, bench, device):
    if data.params["function"] == "gelu":
        check_gelu(data, bench, device)
    else:
        check_each(data, bench, device, FUNCTIONS[data.params["function"]])
