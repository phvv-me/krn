"""Elementary function folder E1 in JAX: log1p under jax.jit, ready before it returns."""

import jax
import jax.numpy as jnp
import numpy as np
from kbench import setup


@jax.jit
def _log1p(x: jax.Array) -> jax.Array:
    return jnp.log1p(x)


def log1p(x: jax.Array) -> jax.Array:
    return _log1p(x).block_until_ready()


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.asarray(bench(log1p)(jnp.asarray(x))))
