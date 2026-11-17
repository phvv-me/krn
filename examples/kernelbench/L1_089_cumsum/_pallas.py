"""KernelBench level 1, problem 89 in Pallas: the cumulative sum of each row, one program per row through jax.vmap.
Each row streams in 1024-element blocks, each scanned with jnp.cumsum and offset by a carry that holds the running
total in every lane, so the carry is a vector and no scalar loop state is needed."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as pltriton
from kbench import setup

BLOCK = 1024


def _cumsum_row(x_ref, y_ref) -> None:
    n = x_ref.shape[0]

    def block(i, carry):
        cols = i * BLOCK + jnp.arange(BLOCK)
        mask = cols < n
        x = pltriton.load(x_ref.at[cols], mask=mask, other=0.0)
        pltriton.store(y_ref.at[cols], jnp.cumsum(x) + carry, mask=mask)
        return carry + jnp.sum(x)

    lax.fori_loop(0, pl.cdiv(n, BLOCK), block, jnp.zeros(BLOCK))


@jax.jit
def _cumsum_rows(x: jax.Array) -> jax.Array:
    row = pl.pallas_call(
        _cumsum_row,
        out_shape=jax.ShapeDtypeStruct(x.shape[1:], x.dtype),
        compiler_params=pltriton.CompilerParams(num_warps=4),
    )
    return jax.vmap(row)(x)


def cumsum_rows(x: jax.Array) -> jax.Array:
    return _cumsum_rows(x).block_until_ready()


@setup
def check(data, bench):
    if jax.default_backend() not in {"cuda", "gpu"}:
        pytest.skip("unsupported: pallas here lowers through the Triton GPU backend, which needs a CUDA device")
    (x,) = data.inputs
    data.check(np.asarray(bench(cumsum_rows)(jnp.asarray(x))))
