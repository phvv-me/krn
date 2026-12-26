"""C = A @ B and C = A.T @ B in JAX under jax.jit. XLA contracts the leading axis of A without a copy, and the GEMM runs
at highest precision, so the result is exact float32 and not TF32."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from kbench import setup


@partial(jax.jit, static_argnames="transposed")
def _matmul(a: jax.Array, b: jax.Array, transposed: bool) -> jax.Array:
    with jax.default_matmul_precision("highest"):
        return (a.T if transposed else a) @ b


def matmul(a: jax.Array, b: jax.Array, transposed: bool) -> jax.Array:
    return _matmul(a, b, transposed=transposed).block_until_ready()


@setup
def check(data, bench):
    a, b = data.inputs
    data.check(np.asarray(bench(partial(matmul, **data.params))(jnp.asarray(a), jnp.asarray(b))))
