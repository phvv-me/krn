"""PyTorch's semi-structured tensor, whose product is cuSPARSELt's default kernel, planned on every call."""

from functools import partial

import pytest
import torch
from kbench import setup
from kbench.tensors import hold, to_numpy
from torch.sparse import to_sparse_semi_structured

from tests.bench.common.py.dense_operand import dense
from tests.bench.common.py.packed_rows import check_output

from . import common


@setup
@pytest.mark.usefixtures("cuda_device")
def check(data, bench):
    a, b = data.inputs
    common.need_halves(a)
    packed = to_sparse_semi_structured(dense(data, a, partial(hold, device="cuda")))
    data.storage_bytes = sum(x.nbytes for x in (packed.packed, packed.meta) if x is not None)
    data.metadata_bytes = data.storage_bytes - a.nbytes // 2
    data.product_route = "torch_semi_structured"
    common.charge(data)
    out = bench(torch.mm)(packed, hold(common.whole_columns(b), "cuda"))
    check_output(data, to_numpy(out)[:, : b.shape[1]])
