"""Elementary function folder E1 in CuPy: erf from cupyx, with the stream synchronized before the result is returned."""

import cupy as cp
import cupyx.scipy.special
import pytest
from kbench import setup


def erf(x: cp.ndarray) -> cp.ndarray:
    y = cupyx.scipy.special.erf(x)
    cp.cuda.Stream.null.synchronize()
    return y


@setup
def check(data, bench):
    if not cp.cuda.is_available():
        pytest.skip("unsupported: cupy needs a CUDA device here")
    (x,) = data.inputs
    data.check(cp.asnumpy(bench(erf)(cp.asarray(x))))
