"""KernelBench level 1, problem 47 in CuPy: cp.sum over dimension 1 with keepdims, with the stream synchronized before
the result is returned. The 8 GiB input at the kb size is allocated outside CuPy's memory pool, so the run gives its
memory back to the driver when it ends; a pool would keep it, and JAX and Pallas, which run after this in the same
session on the same card, would find no room."""

import cupy as cp
import pytest
from kbench import setup


def sum_over_dim1(x: cp.ndarray) -> cp.ndarray:
    y = cp.sum(x, axis=1, keepdims=True)
    cp.cuda.Stream.null.synchronize()
    return y


@setup
def check(data, bench):
    if not cp.cuda.is_available():
        pytest.skip("unsupported: cupy needs a CUDA device here")
    (x,) = data.inputs
    with cp.cuda.using_allocator(cp.cuda.malloc_async):
        device_x = cp.asarray(x)
    data.check(cp.asnumpy(bench(sum_over_dim1)(device_x)))
