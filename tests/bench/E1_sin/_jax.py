"""Elementary function folder E1 in JAX: sin under jax.jit, ready before it returns."""

import jax
import jax.numpy as jnp
import numpy as np
from kbench import setup


@jax.jit
def _sin(x: jax.Array) -> jax.Array:
    return jnp.sin(x)


def sin(x: jax.Array) -> jax.Array:
    return _sin(x).block_until_ready()


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.asarray(bench(sin)(jnp.asarray(x))))
