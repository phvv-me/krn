"""KernelBench level 1, the products of a matrix in MLX: `@`, a broadcast for a diagonal or a scalar, and `mx.triu`
or `mx.tril` over the product."""

import mlx.core as mx
from kbench import setup
from kbench.mlx import hold, to_numpy

from tests.bench.L1_matmul.common import product_call


def product(
    a: mx.array,
    b: mx.array | None = None,
    triangle: str = "",
    diagonal: bool = False,
    scalar: float = 0.0,
    transposed: bool = False,
) -> mx.array:
    if transposed:
        a = a.T
    if b is None:
        out = a * scalar
    elif diagonal:
        out = a[:, None] * b
    elif b.ndim == 1:
        out = (a @ b)[:, None]
    else:
        out = {"upper": mx.triu, "lower": mx.tril}[triangle](a @ b) if triangle else a @ b
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    data.check(to_numpy(bench(product_call(product, data.params))(*map(hold, data.inputs))))
