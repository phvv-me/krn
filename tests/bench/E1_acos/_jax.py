"""Elementary function folder E1 in JAX: arccos under jax.jit, ready before it returns."""

import jax
import jax.numpy as jnp
import numpy as np
from kbench import setup


@jax.jit
def _acos(x: jax.Array) -> jax.Array:
    return jnp.arccos(x)


def acos(x: jax.Array) -> jax.Array:
    return _acos(x).block_until_ready()


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.asarray(bench(acos)(jnp.asarray(x))))
