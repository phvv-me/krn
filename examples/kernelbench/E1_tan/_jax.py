"""Elementary function folder E1 in JAX: tan under jax.jit, ready before it returns."""

import jax
import jax.numpy as jnp
import numpy as np
from kbench import setup


@jax.jit
def _tan(x: jax.Array) -> jax.Array:
    return jnp.tan(x)


def tan(x: jax.Array) -> jax.Array:
    return _tan(x).block_until_ready()


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.asarray(bench(tan)(jnp.asarray(x))))
