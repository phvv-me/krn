"""Elementary function folder E1 in JAX: exp under jax.jit, ready before it returns."""

import jax
import jax.numpy as jnp
import numpy as np
from kbench import setup


@jax.jit
def _exp(x: jax.Array) -> jax.Array:
    return jnp.exp(x)


def exp(x: jax.Array) -> jax.Array:
    return _exp(x).block_until_ready()


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.asarray(bench(exp)(jnp.asarray(x))))
