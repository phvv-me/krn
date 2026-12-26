"""The two GELUs in CuPy, each body fused into one kernel by cupy.fuse, cupyx's erf ufunc included. Nothing in the call
synchronizes: CuPy queues on the primary context, whose synchronize the harness calls."""

import math

import cupy as cp
import pytest
from cupyx.scipy.special import erf
from kbench import setup


@cp.fuse()
def gelu(x):
    return 0.5 * x * (1 + erf(x / math.sqrt(2)))


@cp.fuse()
def new_gelu(x):
    return 0.5 * x * (1 + cp.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


FUNCTIONS = {"gelu": gelu, "new_gelu": new_gelu}


@setup
def check(data, bench):
    if not cp.cuda.is_available():
        pytest.skip("unsupported: cupy needs a CUDA device here")
    (x,) = data.inputs
    data.check(cp.asnumpy(bench(FUNCTIONS[data.params["function"]])(cp.asarray(x))))
