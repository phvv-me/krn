"""The function folders E1 and E2 in JAX: each function under jax.jit, ready before it returns."""

import jax
import jax.numpy as jnp
import jax.scipy.special
import numpy as np
import pytest
from kbench import setup

FUNCTIONS = {
    "acos": jnp.arccos,
    "asin": jnp.arcsin,
    "atan": jnp.arctan,
    "cos": jnp.cos,
    "cosh": jnp.cosh,
    "erf": jax.scipy.special.erf,
    "exp": jnp.exp,
    "exp2": jnp.exp2,
    "expm1": jnp.expm1,
    "floor": jnp.floor,
    "log": jnp.log,
    "log1p": jnp.log1p,
    "log2": jnp.log2,
    "sin": jnp.sin,
    "sinh": jnp.sinh,
    "sqrt": jnp.sqrt,
    "tan": jnp.tan,
    "digamma": jax.scipy.special.digamma,
    "erfc": jax.scipy.special.erfc,
    "erfinv": jax.scipy.special.erfinv,
    "expit": jax.scipy.special.expit,
    "gamma": jax.scipy.special.gamma,
    "gammaln": jax.scipy.special.gammaln,
    "i0": jax.scipy.special.i0,
    "i0e": jax.scipy.special.i0e,
    "i1": jax.scipy.special.i1,
    "ndtr": jax.scipy.special.ndtr,
}


@setup
def check(data, bench):
    (x,) = data.inputs
    if (function := data.params["function"]) not in FUNCTIONS:
        pytest.skip(f"unsupported: jax has no {function}")
    compiled = jax.jit(FUNCTIONS[function])
    data.check(np.asarray(bench(lambda v: compiled(v).block_until_ready())(jnp.asarray(x))))
