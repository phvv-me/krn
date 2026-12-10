"""Square GEMM through krn's dispatcher, including device decoding when the inputs are block-scaled."""

import ml_dtypes
import numpy as np
from kbench import setup

import krn
from krn import T, lib
from tests.bench.common.py.block_products import check_product


def _fp8_matmul(a, b, out):
    return lib.matmul(a, b.T.copy().T, out=out)


@setup
def check(data, bench, device):
    if data.encoded:
        check_product(data, bench, device)
        return
    a, b = (krn.tensor(x, device=device) for x in data.inputs)
    if data.inputs[0].dtype == ml_dtypes.float8_e4m3fn:
        out = krn.empty((a.shape[0], b.shape[1]), dtype=T.f32, device=device)
        product = bench(_fp8_matmul)(a, b, out)
    elif data.inputs[0].dtype in (np.float32, np.float16, ml_dtypes.bfloat16):
        product = bench(lib.plan_matmul(a, b))()
    else:
        product = bench(lib.matmul)(a, b)
    data.check(product.numpy())
