"""KernelBench level 1, problem 1 in CuPy: the product through cuBLAS, whose SGEMM is exact float32 unless a TF32 math
mode is set, with the stream synchronized before the result is returned."""

import cupy as cp
import pytest
from kbench import setup


def matmul(a: cp.ndarray, b: cp.ndarray) -> cp.ndarray:
    c = a @ b
    cp.cuda.Stream.null.synchronize()
    return c


@setup
def check(data, bench):
    if not cp.cuda.is_available():
        pytest.skip("unsupported: cupy needs a CUDA device here")
    a, b = data.inputs
    data.check(cp.asnumpy(bench(matmul)(cp.asarray(a), cp.asarray(b))))
