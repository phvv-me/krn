"""KernelBench level 1, problem 89 in JAX: jnp.cumsum along dimension 1 under jax.jit."""

import jax
import jax.numpy as jnp
import numpy as np
from kbench import setup

# XLA's CUDA work runs in the primary context, so the harness's context synchronize waits for it and the call returns as
# soon as it is queued, as every other GPU language's does. On the CPU backend (the Mac) no synchronize the harness
# makes covers JAX's asynchronous dispatch, so the call blocks there.
BLOCKS = jax.default_backend() == "cpu"


@jax.jit
def _cumsum_rows(x: jax.Array) -> jax.Array:
    return jnp.cumsum(x, axis=1)


def cumsum_rows(x: jax.Array) -> jax.Array:
    sums = _cumsum_rows(x)
    return sums.block_until_ready() if BLOCKS else sums


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.asarray(bench(cumsum_rows)(jnp.asarray(x))))
