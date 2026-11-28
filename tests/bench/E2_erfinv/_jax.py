"""Special function folder E2 in JAX: erfinv under jax.jit, ready before it returns."""

import jax
import jax.numpy as jnp
import jax.scipy.special
import numpy as np
from kbench import setup


@jax.jit
def _erfinv(x: jax.Array) -> jax.Array:
    return jax.scipy.special.erfinv(x)


def erfinv(x: jax.Array) -> jax.Array:
    return _erfinv(x).block_until_ready()


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.asarray(bench(erfinv)(jnp.asarray(x))))
