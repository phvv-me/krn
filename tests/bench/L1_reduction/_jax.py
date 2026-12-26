"""KernelBench level 1, problem 47 in JAX: jnp.sum over dimension 1 with keepdims, under jax.jit."""

import jax
import jax.numpy as jnp
import numpy as np
from kbench import setup


@jax.jit(compiler_options={"xla_gpu_autotune_level": 0})
def _sum_dim1(x: jax.Array) -> jax.Array:
    return jnp.sum(x, axis=1, keepdims=True)


def sum_over_dim1(x: jax.Array) -> jax.Array:
    return _sum_dim1(x).block_until_ready()


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.asarray(bench(sum_over_dim1)(jnp.asarray(x))))
