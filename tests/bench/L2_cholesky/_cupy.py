import cupy as cp
import pytest
from kbench import setup

from . import common


def factor(a: cp.ndarray) -> cp.ndarray:
    out = cp.linalg.cholesky(a)
    cp.cuda.Stream.null.synchronize()
    return out


@setup
def check(data, bench):
    if not cp.cuda.is_available():
        pytest.skip("unsupported: cupy needs a CUDA device here")
    common.check(data, cp.asnumpy(bench(factor)(cp.asarray(common.matrix(*data.inputs)))))
