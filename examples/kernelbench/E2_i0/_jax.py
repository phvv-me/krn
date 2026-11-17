"""Special function folder E2 in JAX: i0 under jax.jit, ready before it returns."""

import jax
import jax.numpy as jnp
import jax.scipy.special
import numpy as np
from kbench import setup


@jax.jit
def _i0(x: jax.Array) -> jax.Array:
    return jax.scipy.special.i0(x)


def i0(x: jax.Array) -> jax.Array:
    return _i0(x).block_until_ready()


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.asarray(bench(i0)(jnp.asarray(x))))
