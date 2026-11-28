"""Special function folder E2 in CuPy: gammaln from cupyx, with the stream synchronized before it returns."""

import cupy as cp
import cupyx.scipy.special
import pytest
from kbench import setup


def gammaln(x: cp.ndarray) -> cp.ndarray:
    y = cupyx.scipy.special.gammaln(x)
    cp.cuda.Stream.null.synchronize()
    return y


@setup
def check(data, bench):
    if not cp.cuda.is_available():
        pytest.skip("unsupported: cupy needs a CUDA device here")
    (x,) = data.inputs
    data.check(cp.asnumpy(bench(gammaln)(cp.asarray(x))))
