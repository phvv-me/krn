"""Special function folder E2 in JAX: i0e under jax.jit, ready before it returns."""

import jax
import jax.numpy as jnp
import jax.scipy.special
import numpy as np
from kbench import setup


@jax.jit
def _i0e(x: jax.Array) -> jax.Array:
    return jax.scipy.special.i0e(x)


def i0e(x: jax.Array) -> jax.Array:
    return _i0e(x).block_until_ready()


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.asarray(bench(i0e)(jnp.asarray(x))))
