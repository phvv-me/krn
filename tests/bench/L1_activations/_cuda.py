"""The two GELUs in Numba-CUDA-MLIR, in float32 with the device erff and tanhf. The tensor is flattened and walked by a
grid-stride loop over 32 blocks per multiprocessor, NVIDIA's "CUDA Pro Tip: Write Flexible Kernels with Grid-Stride
Loops", so any batch launches on one grid axis (gridDim.y stops at 65535). The output buffer is kept between calls of
one shape, as a pooled allocator would, and nothing in the call synchronizes: the harness's context synchronize waits
for the launch."""

import math
from functools import lru_cache, partial

import numpy as np
import pytest
from kbench import setup
from numba_cuda_mlir import cuda

HALF = np.float32(0.5)
ONE = np.float32(1.0)
ROOT2 = np.float32(math.sqrt(2.0))
SQRT_2_OVER_PI = np.float32(math.sqrt(2.0 / math.pi))
CUBIC = np.float32(0.044715)
THREADS = 256
BLOCKS_PER_SM = 32


@cuda.jit
def gelu(x, y):
    for i in range(cuda.grid(1), x.size, cuda.gridsize(1)):
        v = x[i]
        y[i] = HALF * v * (ONE + math.erf(v / ROOT2))


@cuda.jit
def new_gelu(x, y):
    for i in range(cuda.grid(1), x.size, cuda.gridsize(1)):
        v = x[i]
        y[i] = HALF * v * (ONE + math.tanh(SQRT_2_OVER_PI * (v + CUBIC * v * v * v)))


KERNELS = {"gelu": gelu, "new_gelu": new_gelu}


@lru_cache(maxsize=1)
def _output(shape: tuple[int, ...], dtype: np.dtype):
    return cuda.device_array(shape, dtype)


@lru_cache(maxsize=1)
def _blocks() -> int:
    return cuda.get_current_device().MULTIPROCESSOR_COUNT * BLOCKS_PER_SM


def activation(function, x):
    y = _output(x.shape, x.dtype)
    blocks = min(_blocks(), (x.size + THREADS - 1) // THREADS)
    KERNELS[function][blocks, THREADS](x.reshape(x.size), y.reshape(y.size))
    return y


@setup
def check(data, bench):
    if not cuda.is_available():
        pytest.skip("unsupported: Numba-CUDA-MLIR needs a CUDA device here")
    (x,) = data.inputs
    data.check(bench(partial(activation, data.params["function"]))(cuda.to_device(x)).copy_to_host())
