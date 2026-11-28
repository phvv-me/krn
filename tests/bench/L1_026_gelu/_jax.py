"""KernelBench level 1, problem 26 in JAX: jax.nn.gelu with approximate=False, the exact erf form (XLA computes it
through erfc), under jax.jit."""

import jax
import jax.numpy as jnp
import numpy as np
from kbench import setup

# XLA's CUDA work runs in the primary context, so the harness's context synchronize waits for it and the call returns as
# soon as it is queued, as every other GPU language's does. On the CPU backend (the Mac) no synchronize the harness
# makes covers JAX's asynchronous dispatch, so the call blocks there.
BLOCKS = jax.default_backend() == "cpu"


@jax.jit
def _gelu(x: jax.Array) -> jax.Array:
    return jax.nn.gelu(x, approximate=False)


def gelu(x: jax.Array) -> jax.Array:
    y = _gelu(x)
    return y.block_until_ready() if BLOCKS else y


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.asarray(bench(gelu)(jnp.asarray(x))))
