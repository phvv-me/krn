"""KernelBench level 1, problem 40 in CuPy: the two-pass layer norm over the three trailing axes from array operations,
with the stream synchronized before the result is returned."""

import cupy as cp
import pytest
from kbench import setup

AXES = (1, 2, 3)


def layer_norm(x: cp.ndarray) -> cp.ndarray:
    y = (x - x.mean(axis=AXES, keepdims=True)) / cp.sqrt(x.var(axis=AXES, keepdims=True) + 1e-5)
    cp.cuda.Stream.null.synchronize()
    return y


@setup
def check(data, bench):
    if not cp.cuda.is_available():
        pytest.skip("unsupported: cupy needs a CUDA device here")
    (x,) = data.inputs
    data.check(cp.asnumpy(bench(layer_norm)(cp.asarray(x))))
