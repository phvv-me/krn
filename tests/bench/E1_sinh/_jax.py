"""Elementary function folder E1 in JAX: sinh under jax.jit, ready before it returns."""

import jax
import jax.numpy as jnp
import numpy as np
from kbench import setup


@jax.jit
def _sinh(x: jax.Array) -> jax.Array:
    return jnp.sinh(x)


def sinh(x: jax.Array) -> jax.Array:
    return _sinh(x).block_until_ready()


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.asarray(bench(sinh)(jnp.asarray(x))))
