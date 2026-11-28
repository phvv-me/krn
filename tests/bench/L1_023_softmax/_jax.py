"""KernelBench level 1, problem 23 in JAX: jax.nn.softmax over each row under jax.jit, which subtracts the row maximum
before exponentiating."""

import jax
import jax.numpy as jnp
import numpy as np
from kbench import setup

# XLA's CUDA work runs in the primary context, so the harness's context synchronize waits for it and the call returns as
# soon as it is queued, as every other GPU language's does. On the CPU backend (the Mac) no synchronize the harness
# makes covers JAX's asynchronous dispatch, so the call blocks there.
BLOCKS = jax.default_backend() == "cpu"


@jax.jit
def _softmax_rows(x: jax.Array) -> jax.Array:
    return jax.nn.softmax(x, axis=1)


def softmax_rows(x: jax.Array) -> jax.Array:
    rows = _softmax_rows(x)
    return rows.block_until_ready() if BLOCKS else rows


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.asarray(bench(softmax_rows)(jnp.asarray(x))))
