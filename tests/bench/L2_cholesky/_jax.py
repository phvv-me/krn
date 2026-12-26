from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from kbench import setup

from . import common

compiled = jax.jit(partial(jax.lax.linalg.cholesky, symmetrize_input=False))


def factor(a: jax.Array) -> jax.Array:
    return compiled(a).block_until_ready()


@setup
def check(data, bench):
    common.check(data, np.asarray(bench(factor)(jnp.asarray(common.matrix(*data.inputs)))))
