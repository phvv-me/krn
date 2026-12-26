"""The two GELUs in JAX: jax.nn.gelu under jax.jit, exact or in its default tanh form."""

import jax
import jax.numpy as jnp
import numpy as np
from kbench import setup

BLOCKS = jax.default_backend() == "cpu"


@jax.jit
def _gelu(x: jax.Array) -> jax.Array:
    return jax.nn.gelu(x, approximate=False)


@jax.jit
def _new_gelu(x: jax.Array) -> jax.Array:
    return jax.nn.gelu(x)


def gelu(x: jax.Array) -> jax.Array:
    y = _gelu(x)
    return y.block_until_ready() if BLOCKS else y


def new_gelu(x: jax.Array) -> jax.Array:
    y = _new_gelu(x)
    return y.block_until_ready() if BLOCKS else y


FUNCTIONS = {"gelu": gelu, "new_gelu": new_gelu}


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.asarray(bench(FUNCTIONS[data.params["function"]])(jnp.asarray(x))))
