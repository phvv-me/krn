"""KernelBench level 1, problem 88 in JAX: MinGPT's tanh GELU as jax.nn.gelu in its default approximate form, the same
0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x**3))) expression, under jax.jit."""

import jax
import jax.numpy as jnp
import numpy as np
from kbench import setup


@jax.jit
def _gelu(x: jax.Array) -> jax.Array:
    return jax.nn.gelu(x)


def gelu(x: jax.Array) -> jax.Array:
    return _gelu(x).block_until_ready()


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.asarray(bench(gelu)(jnp.asarray(x))))
