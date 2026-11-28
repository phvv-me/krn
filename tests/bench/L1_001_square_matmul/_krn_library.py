"""KernelBench level 1, problem 1 in krn: the square product as the host call `lib.matmul(a, b)` on device tensors.

The dispatcher picks the route, as a user's call does: the vendor's library where the device has one (cuBLASLt on an
NVIDIA card), krn's own kernels elsewhere. FP8 operands go to cuBLASLt's FP8 product, which takes b in the TN layout,
so the timed call lays b out as the transposed view of an (n, k) copy, as torch's `_scaled_mm` version does.
"""

import ml_dtypes
from kbench import setup

import krn
from krn import lib
from krn import types as T


def matmul(a, b):
    return lib.matmul(a, b)


def _fp8_matmul(a, b, out):
    return lib.matmul(a, b.T.copy().T, out=out)


@setup
def check(data, bench, device):
    a, b = (krn.tensor(x, device=device) for x in data.inputs)
    if data.inputs[0].dtype == ml_dtypes.float8_e4m3fn:
        out = krn.empty((a.shape[0], b.shape[1]), dtype=T.f32, device=device)
        data.check(bench(_fp8_matmul)(a, b, out).numpy())
    else:
        data.check(bench(matmul)(a, b).numpy())
