"""Pallas's Triton lowering has no rule for `lax.erf`, nor for the `fmuladd` primitive that `lax.polynomial` binds,
so `lax.erf_inv`, whose accurate path evaluates polynomials, stopped compiling too. Each case is one Pallas kernel on
the Triton backend; the last runs `erf_inv` with `jax_accurate_erf_inv` off. JAX and the standard library only; run on
an NVIDIA GPU: `python repro.py`."""

import logging
from importlib.metadata import version

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as pltriton

CASES = (
    ("fma", lambda v: lax.fma(v, v, v)),
    ("fmuladd", lambda v: lax.fmuladd(v, v, v)),
    ("polynomial", lambda v: lax.polynomial(v, (1.0, 5.0, 2.0))),
    ("erf_inv", lax.erf_inv),
    ("erf", lax.erf),
    ("erf_inv, jax_accurate_erf_inv off", lax.erf_inv),
)
x = jnp.linspace(-0.9, 0.9, 128, dtype=jnp.float32)
logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.info("jax %s, jaxlib %s, %s", version("jax"), version("jaxlib"), jax.devices()[0].device_kind)
for name, function in CASES:
    if name.endswith("off"):
        jax.config.update("jax_accurate_erf_inv", val=False)

    def _kernel(x_ref, y_ref, function=function) -> None:
        y_ref[...] = function(x_ref[...])

    call = pl.pallas_call(
        _kernel, out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype), compiler_params=pltriton.CompilerParams()
    )
    try:
        error = float(jnp.max(jnp.abs(call(x) - function(x))))
    except NotImplementedError as refusal:
        logging.info("%s: NotImplementedError: %s", name, str(refusal).splitlines()[0])
    else:
        logging.info("%s: compiled, max abs difference from XLA %.3g", name, error)
