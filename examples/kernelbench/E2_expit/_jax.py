"""Special function folder E2 in JAX: expit under jax.jit, ready before it returns."""

import jax
import jax.numpy as jnp
import jax.scipy.special
import numpy as np
from kbench import setup


@jax.jit
def _expit(x: jax.Array) -> jax.Array:
    return jax.scipy.special.expit(x)


def expit(x: jax.Array) -> jax.Array:
    return _expit(x).block_until_ready()


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.asarray(bench(expit)(jnp.asarray(x))))
