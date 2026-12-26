import pytest
import torch
from kbench import setup
from kbench.tensors import to_numpy

from tests.bench.common.py.gram_rows import bands, merge
from tests.bench.common.py.torch_rows import compressed

from . import common


def gram(packed):
    x, ids, unit = bands(packed)
    rows = x.float()
    return merge(torch.bmm(rows, rows.transpose(1, 2)), ids, unit)


@setup
@pytest.mark.usefixtures("cuda_device")
def check(data, bench):
    packed = common.pack(data, compressed)
    data.product_route = "torch_interval_gram"
    common.charge(data)
    common.check(data, to_numpy(bench(gram)(packed)))
