"""Special function folder E2 in JAX: gammaln under jax.jit, ready before it returns."""

import jax
import jax.numpy as jnp
import jax.scipy.special
import numpy as np
from kbench import setup


@jax.jit
def _gammaln(x: jax.Array) -> jax.Array:
    return jax.scipy.special.gammaln(x)


def gammaln(x: jax.Array) -> jax.Array:
    return _gammaln(x).block_until_ready()


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.asarray(bench(gammaln)(jnp.asarray(x))))
