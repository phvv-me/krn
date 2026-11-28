"""Special function folder E2 in JAX: gamma under jax.jit, ready before it returns."""

import jax
import jax.numpy as jnp
import jax.scipy.special
import numpy as np
from kbench import setup


@jax.jit
def _gamma(x: jax.Array) -> jax.Array:
    return jax.scipy.special.gamma(x)


def gamma(x: jax.Array) -> jax.Array:
    return _gamma(x).block_until_ready()


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.asarray(bench(gamma)(jnp.asarray(x))))
