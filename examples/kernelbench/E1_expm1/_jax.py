"""Elementary function folder E1 in JAX: expm1 under jax.jit, ready before it returns."""

import jax
import jax.numpy as jnp
import numpy as np
from kbench import setup


@jax.jit
def _expm1(x: jax.Array) -> jax.Array:
    return jnp.expm1(x)


def expm1(x: jax.Array) -> jax.Array:
    return _expm1(x).block_until_ready()


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.asarray(bench(expm1)(jnp.asarray(x))))
