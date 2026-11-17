"""Elementary function folder E1 in CuPy: log1p, with the stream synchronized before the result is returned."""

import cupy as cp
import pytest
from kbench import setup


def log1p(x: cp.ndarray) -> cp.ndarray:
    y = cp.log1p(x)
    cp.cuda.Stream.null.synchronize()
    return y


@setup
def check(data, bench):
    if not cp.cuda.is_available():
        pytest.skip("unsupported: cupy needs a CUDA device here")
    (x,) = data.inputs
    data.check(cp.asnumpy(bench(log1p)(cp.asarray(x))))
