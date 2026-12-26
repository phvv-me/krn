"""C = A @ B and C = A.T @ B in CuPy through cuBLAS, which takes the transposed view without a copy and whose SGEMM is
exact float32 unless a TF32 math mode is set."""

from functools import partial

import cupy as cp
import pytest
from kbench import setup


def matmul(a: cp.ndarray, b: cp.ndarray, transposed: bool) -> cp.ndarray:
    return (a.T if transposed else a) @ b


@setup
def check(data, bench):
    if not cp.cuda.is_available():
        pytest.skip("unsupported: cupy needs a CUDA device here")
    a, b = data.inputs
    data.check(cp.asnumpy(bench(partial(matmul, **data.params))(cp.asarray(a), cp.asarray(b))))
