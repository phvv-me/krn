"""Special function folder E2 in JAX: digamma under jax.jit, ready before it returns."""

import jax
import jax.numpy as jnp
import jax.scipy.special
import numpy as np
from kbench import setup


@jax.jit
def _digamma(x: jax.Array) -> jax.Array:
    return jax.scipy.special.digamma(x)


def digamma(x: jax.Array) -> jax.Array:
    return _digamma(x).block_until_ready()


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.asarray(bench(digamma)(jnp.asarray(x))))
