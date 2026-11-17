"""KernelBench level 1, problem 26 in CuPy: the exact GELU, 0.5 x (1 + erf(x / sqrt 2)), with cupy.fuse fusing the
elementwise body and cupyx's erf ufunc, and the stream synchronized before the result is returned."""

import math

import cupy as cp
import pytest
from cupyx.scipy.special import erf
from kbench import setup


@cp.fuse()
def _gelu(x):
    return 0.5 * x * (1 + erf(x / math.sqrt(2)))


def gelu(x: cp.ndarray) -> cp.ndarray:
    y = _gelu(x)
    cp.cuda.Stream.null.synchronize()
    return y


@setup
def check(data, bench):
    if not cp.cuda.is_available():
        pytest.skip("unsupported: cupy needs a CUDA device here")
    (x,) = data.inputs
    data.check(cp.asnumpy(bench(gelu)(cp.asarray(x))))
