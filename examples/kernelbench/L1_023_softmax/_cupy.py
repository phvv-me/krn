"""KernelBench level 1, problem 23 in CuPy: the row softmax from array operations, with the row maximum subtracted
before the exponential and the stream synchronized before the result is returned."""

import cupy as cp
import pytest
from kbench import setup


def softmax_rows(x: cp.ndarray) -> cp.ndarray:
    e = cp.exp(x - x.max(axis=1, keepdims=True))
    y = e / e.sum(axis=1, keepdims=True)
    cp.cuda.Stream.null.synchronize()
    return y


@setup
def check(data, bench):
    if not cp.cuda.is_available():
        pytest.skip("unsupported: cupy needs a CUDA device here")
    (x,) = data.inputs
    data.check(cp.asnumpy(bench(softmax_rows)(cp.asarray(x))))
