"""KernelBench level 1, problem 16 in JAX: the transposed-left product under jax.jit. XLA contracts the leading axis
of A without a copy, and the GEMM runs at highest precision so the result is exact float32 and not TF32."""

import jax
import jax.numpy as jnp
import numpy as np
from kbench import setup


@jax.jit
def _matmul(a: jax.Array, b: jax.Array) -> jax.Array:
    with jax.default_matmul_precision("highest"):
        return a.T @ b


def matmul(a: jax.Array, b: jax.Array) -> jax.Array:
    return _matmul(a, b).block_until_ready()


@setup
def check(data, bench):
    a, b = data.inputs
    data.check(np.asarray(bench(matmul)(jnp.asarray(a), jnp.asarray(b))))
