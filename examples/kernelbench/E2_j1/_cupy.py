"""Special function folder E2 in CuPy: j1 from cupyx, with the stream synchronized before it returns."""

import cupy as cp
import cupyx.scipy.special
import pytest
from kbench import setup


def j1(x: cp.ndarray) -> cp.ndarray:
    y = cupyx.scipy.special.j1(x)
    cp.cuda.Stream.null.synchronize()
    return y


@setup
def check(data, bench):
    if not cp.cuda.is_available():
        pytest.skip("unsupported: cupy needs a CUDA device here")
    (x,) = data.inputs
    data.check(cp.asnumpy(bench(j1)(cp.asarray(x))))
