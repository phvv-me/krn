"""KernelBench level 1, problem 1 in Pallas: the square product, one program per 128 by 128 output tile that streams K
in 32-column blocks through the Triton backend's dot at IEEE float32. Adapted from the upstream Triton matmul test
kernel, with masks for the ragged edge tiles and no grouped tile order."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as pltriton
from kbench import setup

BM, BN, BK = 128, 128, 32


def _matmul_tile(a_ref, b_ref, c_ref, *, m: int, k: int, n: int) -> None:
    rows = pl.program_id(0) * BM + jnp.arange(BM)
    cols = pl.program_id(1) * BN + jnp.arange(BN)

    def block(i, acc):
        depth = i * BK + jnp.arange(BK)
        a_mask = (rows[:, None] < m) & (depth[None, :] < k)
        b_mask = (depth[:, None] < k) & (cols[None, :] < n)
        a = pltriton.load(a_ref.at[rows[:, None], depth[None, :]], mask=a_mask, other=0.0)
        b = pltriton.load(b_ref.at[depth[:, None], cols[None, :]], mask=b_mask, other=0.0)
        return acc + pltriton.dot(a, b, precision=lax.Precision.HIGHEST)

    acc = lax.fori_loop(0, pl.cdiv(k, BK), block, jnp.zeros((BM, BN), jnp.float32))
    c_mask = (rows[:, None] < m) & (cols[None, :] < n)
    pltriton.store(c_ref.at[rows[:, None], cols[None, :]], acc, mask=c_mask)


@jax.jit
def _matmul(a: jax.Array, b: jax.Array) -> jax.Array:
    m, k = a.shape
    n = b.shape[1]
    return pl.pallas_call(
        functools.partial(_matmul_tile, m=m, k=k, n=n),
        grid=(pl.cdiv(m, BM), pl.cdiv(n, BN)),
        out_shape=jax.ShapeDtypeStruct((m, n), jnp.float32),
        compiler_params=pltriton.CompilerParams(num_warps=8),
    )(a, b)


def matmul(a: jax.Array, b: jax.Array) -> jax.Array:
    return _matmul(a, b).block_until_ready()


@setup
def check(data, bench):
    if jax.default_backend() not in {"cuda", "gpu"}:
        pytest.skip("unsupported: pallas here lowers through the Triton GPU backend, which needs a CUDA device")
    a, b = data.inputs
    data.check(np.asarray(bench(matmul)(jnp.asarray(a), jnp.asarray(b))))
