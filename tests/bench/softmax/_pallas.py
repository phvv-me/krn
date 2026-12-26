"""KernelBench level 1, problem 23 in Pallas: the softmax of each row, one program per row through jax.vmap. The row
streams through 4096-column blocks twice, first for per-lane running maxima and scaled sums, then for the normalized
values, so one kernel serves any row length. Adapted from the upstream row softmax, which loads the whole row as one
block. Blocks are addressed with pl.ds, a contiguous slice, and the call returns without block_until_ready, since the
harness's context synchronize waits for JAX's work. Per-lane state ran as fast as one (max, sum) per block (3025 and
3032 us at mid on the RTX 3090)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as pltriton
from kbench import setup

BLOCK = 4096


def _softmax_row(x_ref, y_ref) -> None:
    n = x_ref.shape[0]
    blocks = pl.cdiv(n, BLOCK)

    def stats(i, carry):
        m, s = carry
        cols = i * BLOCK + jnp.arange(BLOCK)
        x = pltriton.load(x_ref.at[pl.ds(i * BLOCK, BLOCK)], mask=cols < n, other=-jnp.inf)
        m_new = jnp.maximum(m, x)
        return m_new, s * jnp.exp(m - m_new) + jnp.exp(x - m_new)

    lowest = jnp.finfo(jnp.float32).min
    m, s = lax.fori_loop(0, blocks, stats, (jnp.full(BLOCK, lowest), jnp.zeros(BLOCK)))
    top = jnp.max(m)
    total = jnp.sum(s * jnp.exp(m - top))

    @pl.loop(0, blocks)
    def write(i):
        cols = i * BLOCK + jnp.arange(BLOCK)
        mask = cols < n
        x = pltriton.load(x_ref.at[pl.ds(i * BLOCK, BLOCK)], mask=mask, other=-jnp.inf)
        pltriton.store(y_ref.at[pl.ds(i * BLOCK, BLOCK)], jnp.exp(x - top) / total, mask=mask)


@jax.jit
def softmax_rows(x: jax.Array) -> jax.Array:
    row = pl.pallas_call(
        _softmax_row,
        out_shape=jax.ShapeDtypeStruct(x.shape[1:], x.dtype),
        compiler_params=pltriton.CompilerParams(num_warps=8),
    )
    return jax.vmap(row)(x)


@setup
def check(data, bench):
    if jax.default_backend() not in {"cuda", "gpu"}:
        pytest.skip("unsupported: pallas here lowers through the Triton GPU backend, which needs a CUDA device")
    (x,) = data.inputs
    data.check(np.asarray(bench(softmax_rows)(jnp.asarray(x))))
