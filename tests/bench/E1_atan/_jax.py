"""Elementary function folder E1 in JAX: arctan under jax.jit, ready before it returns."""

import jax
import jax.numpy as jnp
import numpy as np
from kbench import setup


@jax.jit
def _atan(x: jax.Array) -> jax.Array:
    return jnp.arctan(x)


def atan(x: jax.Array) -> jax.Array:
    return _atan(x).block_until_ready()


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.asarray(bench(atan)(jnp.asarray(x))))
