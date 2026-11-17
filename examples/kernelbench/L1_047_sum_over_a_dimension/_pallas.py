"""KernelBench level 1, problem 47 in Pallas: the sum over dimension 1, kept as an axis of length one. The grid is one
program per batch row and 128-column block. Each program streams dimension 1 in 64-row tiles into a (64, 128)
accumulator and sums the accumulator over its rows at the end."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as pltriton
from kbench import setup

BR, BC = 64, 128


def _sum_tile(x_ref, y_ref, *, dim1: int, dim2: int) -> None:
    b = pl.program_id(0)
    cols = pl.program_id(1) * BC + jnp.arange(BC)

    def block(i, acc):
        rows = i * BR + jnp.arange(BR)
        mask = (rows[:, None] < dim1) & (cols[None, :] < dim2)
        return acc + pltriton.load(x_ref.at[b, rows[:, None], cols[None, :]], mask=mask, other=0.0)

    total = lax.fori_loop(0, pl.cdiv(dim1, BR), block, jnp.zeros((BR, BC), jnp.float32))
    pltriton.store(y_ref.at[b, 0, cols], jnp.sum(total, axis=0), mask=cols < dim2)


@jax.jit
def _sum_dim1(x: jax.Array) -> jax.Array:
    batch, dim1, dim2 = x.shape
    return pl.pallas_call(
        functools.partial(_sum_tile, dim1=dim1, dim2=dim2),
        grid=(batch, pl.cdiv(dim2, BC)),
        out_shape=jax.ShapeDtypeStruct((batch, 1, dim2), x.dtype),
        compiler_params=pltriton.CompilerParams(num_warps=8),
    )(x)


def sum_over_dim1(x: jax.Array) -> jax.Array:
    return _sum_dim1(x).block_until_ready()


@setup
def check(data, bench):
    if jax.default_backend() not in {"cuda", "gpu"}:
        pytest.skip("unsupported: pallas here lowers through the Triton GPU backend, which needs a CUDA device")
    (x,) = data.inputs
    data.check(np.asarray(bench(sum_over_dim1)(jnp.asarray(x))))
