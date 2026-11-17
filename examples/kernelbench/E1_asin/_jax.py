"""Elementary function folder E1 in JAX: arcsin under jax.jit, ready before it returns."""

import jax
import jax.numpy as jnp
import numpy as np
from kbench import setup


@jax.jit
def _asin(x: jax.Array) -> jax.Array:
    return jnp.arcsin(x)


def asin(x: jax.Array) -> jax.Array:
    return _asin(x).block_until_ready()


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.asarray(bench(asin)(jnp.asarray(x))))
