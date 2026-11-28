"""KernelBench level 1, problem 40 in JAX: jax.nn.standardize over the three trailing axes with eps 1e-5, under jax.jit.
algorithm="stable" is the two-pass population variance of the reference, not the one-pass default."""

import jax
import jax.numpy as jnp
import numpy as np
from kbench import setup

# XLA's CUDA work runs in the primary context, so the harness's context synchronize waits for it and the call returns as
# soon as it is queued, as every other GPU language's does. On the CPU backend (the Mac) no synchronize the harness
# makes covers JAX's asynchronous dispatch, so the call blocks there.
BLOCKS = jax.default_backend() == "cpu"


@jax.jit
def _layer_norm(x: jax.Array) -> jax.Array:
    return jax.nn.standardize(x, axis=(1, 2, 3), epsilon=1e-5, algorithm="stable")


def layer_norm(x: jax.Array) -> jax.Array:
    y = _layer_norm(x)
    return y.block_until_ready() if BLOCKS else y


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.asarray(bench(layer_norm)(jnp.asarray(x))))
