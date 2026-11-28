"""KernelBench level 1, problem 26 in CuPy: the exact GELU, 0.5 x (1 + erf(x / sqrt 2)), with cupy.fuse fusing the
elementwise body and cupyx's erf ufunc into one kernel. Nothing in the call synchronizes: CuPy queues on the primary
context, whose synchronize the harness calls."""

import math

import cupy as cp
import pytest
from cupyx.scipy.special import erf
from kbench import setup


@cp.fuse()
def gelu(x):
    return 0.5 * x * (1 + erf(x / math.sqrt(2)))


@setup
def check(data, bench):
    if not cp.cuda.is_available():
        pytest.skip("unsupported: cupy needs a CUDA device here")
    (x,) = data.inputs
    data.check(cp.asnumpy(bench(gelu)(cp.asarray(x))))
