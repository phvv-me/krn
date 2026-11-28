"""Special function folder E2 in JAX: erfc under jax.jit, ready before it returns."""

import jax
import jax.numpy as jnp
import jax.scipy.special
import numpy as np
from kbench import setup


@jax.jit
def _erfc(x: jax.Array) -> jax.Array:
    return jax.scipy.special.erfc(x)


def erfc(x: jax.Array) -> jax.Array:
    return _erfc(x).block_until_ready()


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.asarray(bench(erfc)(jnp.asarray(x))))
