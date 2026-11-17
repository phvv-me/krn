"""Elementary function folder E1 in JAX: sqrt under jax.jit, ready before it returns."""

import jax
import jax.numpy as jnp
import numpy as np
from kbench import setup


@jax.jit
def _sqrt(x: jax.Array) -> jax.Array:
    return jnp.sqrt(x)


def sqrt(x: jax.Array) -> jax.Array:
    return _sqrt(x).block_until_ready()


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.asarray(bench(sqrt)(jnp.asarray(x))))
