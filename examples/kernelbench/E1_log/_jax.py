"""Elementary function folder E1 in JAX: log under jax.jit, ready before it returns."""

import jax
import jax.numpy as jnp
import numpy as np
from kbench import setup


@jax.jit
def _log(x: jax.Array) -> jax.Array:
    return jnp.log(x)


def log(x: jax.Array) -> jax.Array:
    return _log(x).block_until_ready()


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.asarray(bench(log)(jnp.asarray(x))))
