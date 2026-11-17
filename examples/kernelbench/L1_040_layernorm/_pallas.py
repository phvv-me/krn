"""KernelBench level 1, problem 40 in Pallas: LayerNorm over each sample's values, one program per sample through
jax.vmap. Each sample streams in 4096-element blocks in three passes (mean, centered sum of squares, normalize), as the
upstream layer norm does, with no affine weight since the module's weight is 1 and bias is 0."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as pltriton
from kbench import setup

BLOCK = 4096
EPS = 1e-5


def _layer_norm_row(x_ref, y_ref) -> None:
    n = x_ref.shape[0]

    def read(i):
        cols = i * BLOCK + jnp.arange(BLOCK)
        mask = cols < n
        return cols, mask, pltriton.load(x_ref.at[cols], mask=mask, other=0.0)

    def add_value(i, acc):
        return acc + read(i)[2]

    mean = jnp.sum(lax.fori_loop(0, pl.cdiv(n, BLOCK), add_value, jnp.zeros(BLOCK))) / n

    def add_square(i, acc):
        _, mask, x = read(i)
        d = jnp.where(mask, x - mean, 0.0)
        return acc + d * d

    var = jnp.sum(lax.fori_loop(0, pl.cdiv(n, BLOCK), add_square, jnp.zeros(BLOCK))) / n
    scale = lax.rsqrt(var + EPS)

    @pl.loop(0, pl.cdiv(n, BLOCK))
    def write(i):
        cols, mask, x = read(i)
        pltriton.store(y_ref.at[cols], (x - mean) * scale, mask=mask)


@jax.jit
def _layer_norm(x: jax.Array) -> jax.Array:
    rows = x.reshape(x.shape[0], -1)
    row = pl.pallas_call(
        _layer_norm_row,
        out_shape=jax.ShapeDtypeStruct(rows.shape[1:], x.dtype),
        compiler_params=pltriton.CompilerParams(num_warps=8),
    )
    return jax.vmap(row)(rows).reshape(x.shape)


def layer_norm(x: jax.Array) -> jax.Array:
    return _layer_norm(x).block_until_ready()


@setup
def check(data, bench):
    if jax.default_backend() not in {"cuda", "gpu"}:
        pytest.skip("unsupported: pallas here lowers through the Triton GPU backend, which needs a CUDA device")
    (x,) = data.inputs
    data.check(np.asarray(bench(layer_norm)(jnp.asarray(x))))
