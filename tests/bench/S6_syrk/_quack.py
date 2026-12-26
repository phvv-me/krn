"""QuACK batched GEMM over the stored bands with a full FP32 result."""

import pytest
import torch
from kbench import setup
from kbench.tensors import to_numpy

from tests.bench.common.py.gram_rows import bands, merge
from tests.bench.common.py.quack_gemm import gemm_for
from tests.bench.common.py.torch_rows import compressed

from . import common


def gram(packed, gemm):
    x, ids, unit = bands(packed)
    rows = x.shape[1]
    if rows % 4:
        x = torch.nn.functional.pad(x, (0, 0, 0, -rows % 4))
    elif x.stride(-1) != 1 and x.stride(-1) % 8:
        x = x.contiguous()
    products = gemm(x, x.mT, out_dtype=torch.float32)
    return merge(products[:, :rows, :rows] if rows % 4 else products, ids, unit)


def compare(data, bench, *, symmetric):
    gemm = gemm_for(data, symmetric=symmetric)
    data.product_route = "quack_symmetric_interval_gram" if symmetric else "quack_tuned_interval_gram"
    packed = common.pack(data, compressed)
    common.charge(data)
    common.check(data, to_numpy(bench(gram)(packed, gemm)))


@setup
@pytest.mark.usefixtures("cuda_device")
def check(data, bench):
    compare(data, bench, symmetric=False)
