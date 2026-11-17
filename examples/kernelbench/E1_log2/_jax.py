"""Elementary function folder E1 in JAX: log2 under jax.jit, ready before it returns."""

import jax
import jax.numpy as jnp
import numpy as np
from kbench import setup


@jax.jit
def _log2(x: jax.Array) -> jax.Array:
    return jnp.log2(x)


def log2(x: jax.Array) -> jax.Array:
    return _log2(x).block_until_ready()


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.asarray(bench(log2)(jnp.asarray(x))))
