"""Elementary function folder E1 in CuPy: exp2, with the stream synchronized before the result is returned."""

import cupy as cp
import pytest
from kbench import setup


def exp2(x: cp.ndarray) -> cp.ndarray:
    y = cp.exp2(x)
    cp.cuda.Stream.null.synchronize()
    return y


@setup
def check(data, bench):
    if not cp.cuda.is_available():
        pytest.skip("unsupported: cupy needs a CUDA device here")
    (x,) = data.inputs
    data.check(cp.asnumpy(bench(exp2)(cp.asarray(x))))
