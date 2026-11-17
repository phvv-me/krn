"""Elementary function folder E1 in JAX: erf under jax.jit, ready before it returns."""

import jax
import jax.numpy as jnp
import jax.scipy.special
import numpy as np
from kbench import setup


@jax.jit
def _erf(x: jax.Array) -> jax.Array:
    return jax.scipy.special.erf(x)


def erf(x: jax.Array) -> jax.Array:
    return _erf(x).block_until_ready()


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.asarray(bench(erf)(jnp.asarray(x))))
