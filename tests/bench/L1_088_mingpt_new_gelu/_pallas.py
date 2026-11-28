"""KernelBench level 1, problem 88 in Pallas: MinGPT's tanh GELU, one program per row through jax.vmap, streaming each
row in 4096-element blocks. The tanh lowers to libdevice tanhf at float32."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as pltriton
from kbench import setup

BLOCK = 4096


def _gelu_row(x_ref, y_ref) -> None:
    n = x_ref.shape[0]

    @pl.loop(0, pl.cdiv(n, BLOCK))
    def body(i):
        cols = i * BLOCK + jnp.arange(BLOCK)
        mask = cols < n
        x = pltriton.load(x_ref.at[cols], mask=mask, other=0.0)
        z = math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)
        pltriton.store(y_ref.at[cols], 0.5 * x * (1 + jnp.tanh(z)), mask=mask)


@jax.jit
def _gelu(x: jax.Array) -> jax.Array:
    row = pl.pallas_call(
        _gelu_row,
        out_shape=jax.ShapeDtypeStruct(x.shape[1:], x.dtype),
        compiler_params=pltriton.CompilerParams(num_warps=8),
    )
    return jax.vmap(row)(x)


def gelu(x: jax.Array) -> jax.Array:
    return _gelu(x).block_until_ready()


@setup
def check(data, bench):
    if jax.default_backend() not in {"cuda", "gpu"}:
        pytest.skip("unsupported: pallas here lowers through the Triton GPU backend, which needs a CUDA device")
    (x,) = data.inputs
    data.check(np.asarray(bench(gelu)(jnp.asarray(x))))
