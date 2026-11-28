"""KernelBench level 1, problem 1 in JAX: the square product under jax.jit, with the GEMM at highest precision so the
result is exact float32 and not TF32."""

import jax
import jax.numpy as jnp
import numpy as np
from kbench import setup


@jax.jit
def _matmul(a: jax.Array, b: jax.Array) -> jax.Array:
    with jax.default_matmul_precision("highest"):
        return a @ b


def matmul(a: jax.Array, b: jax.Array) -> jax.Array:
    return _matmul(a, b).block_until_ready()


@setup
def check(data, bench):
    a, b = data.inputs
    data.check(np.asarray(bench(matmul)(jnp.asarray(a), jnp.asarray(b))))
