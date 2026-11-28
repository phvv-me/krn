"""KernelBench level 1, problem 88 in CuPy: MinGPT's tanh GELU as one fused cupy.fuse body, with the stream synchronized
before the result is returned."""

import math

import cupy as cp
import pytest
from kbench import setup


@cp.fuse()
def _gelu(x):
    return 0.5 * x * (1 + cp.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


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
