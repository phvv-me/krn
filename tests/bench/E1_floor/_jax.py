"""Elementary function folder E1 in JAX: floor under jax.jit, ready before it returns."""

import jax
import jax.numpy as jnp
import numpy as np
from kbench import setup


@jax.jit
def _floor(x: jax.Array) -> jax.Array:
    return jnp.floor(x)


def floor(x: jax.Array) -> jax.Array:
    return _floor(x).block_until_ready()


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.asarray(bench(floor)(jnp.asarray(x))))
