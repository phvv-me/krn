"""QuACK batched GEMM over the stored bands with a full FP32 result."""

from functools import partial

import pytest
import torch
from kbench import setup
from kbench.tensors import hold, to_numpy

from tests.bench.common.py.dense_operand import dense
from tests.bench.common.py.gram_rows import bands, merge
from tests.bench.common.py.quack_gemm import gemm_for
from tests.bench.common.py.torch_rows import compressed

from . import common


def products(x, gemm):
    rows = x.shape[1]
    if rows % 4:
        x = torch.nn.functional.pad(x, (0, 0, 0, -rows % 4))
    elif x.stride(-1) != 1 and x.stride(-1) % 8:
        x = x.contiguous()
    result = gemm(x, x.mT, out_dtype=torch.float32)
    return result[:, :rows, :rows] if rows % 4 else result


def gram(packed, gemm):
    x, ids, unit = bands(packed)
    return merge(products(x, gemm), ids, unit)


def whole(x, gemm):
    return products(x[None], gemm)[0]


def compare(data, bench, *, symmetric):
    gemm = gemm_for(data, symmetric=symmetric)
    if data.structure == "symmetric":
        operand, product = dense(data, data.inputs[0], partial(hold, device="cuda")), whole
        data.product_route = "quack_symmetric"
    else:
        operand, product = common.pack(data, compressed), gram
        data.product_route = "quack_symmetric_interval_gram" if symmetric else "quack_tuned_interval_gram"
    common.charge(data)
    common.check(data, to_numpy(bench(product)(operand, gemm)))


@setup
@pytest.mark.usefixtures("cuda_device")
def check(data, bench):
    compare(data, bench, symmetric=False)
