"""Elementary function folder E1 in JAX: exp2 under jax.jit, ready before it returns."""

import jax
import jax.numpy as jnp
import numpy as np
from kbench import setup


@jax.jit
def _exp2(x: jax.Array) -> jax.Array:
    return jnp.exp2(x)


def exp2(x: jax.Array) -> jax.Array:
    return _exp2(x).block_until_ready()


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.asarray(bench(exp2)(jnp.asarray(x))))
