"""Elementary function folder E1 in JAX: cosh under jax.jit, ready before it returns."""

import jax
import jax.numpy as jnp
import numpy as np
from kbench import setup


@jax.jit
def _cosh(x: jax.Array) -> jax.Array:
    return jnp.cosh(x)


def cosh(x: jax.Array) -> jax.Array:
    return _cosh(x).block_until_ready()


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.asarray(bench(cosh)(jnp.asarray(x))))
