"""KernelBench level 1, problem 89 in CuPy: cp.cumsum along dimension 1. Nothing in the call synchronizes: CuPy queues
on the primary context, whose synchronize the harness calls."""

import cupy as cp
import pytest
from kbench import setup


def cumsum_rows(x: cp.ndarray) -> cp.ndarray:
    return cp.cumsum(x, axis=1)


@setup
def check(data, bench):
    if not cp.cuda.is_available():
        pytest.skip("unsupported: cupy needs a CUDA device here")
    (x,) = data.inputs
    data.check(cp.asnumpy(bench(cumsum_rows)(cp.asarray(x))))
