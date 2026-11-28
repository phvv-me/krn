"""Elementary function folder E1 in JAX: cos under jax.jit, ready before it returns."""

import jax
import jax.numpy as jnp
import numpy as np
from kbench import setup


@jax.jit
def _cos(x: jax.Array) -> jax.Array:
    return jnp.cos(x)


def cos(x: jax.Array) -> jax.Array:
    return _cos(x).block_until_ready()


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.asarray(bench(cos)(jnp.asarray(x))))
