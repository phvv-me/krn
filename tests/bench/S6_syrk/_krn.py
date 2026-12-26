from functools import partial

from kbench import setup
from packed_rows import schedule
from padded_rows import padded_pack

import krn
from krn import T
from krn.la import Symmetric
from tests.bench.common.py.dense_operand import dense

from . import common


def gram(rows):
    return krn.la.syrk(rows)


def update(half, x):
    return half.update_(x, beta=0.0)


@setup
def check(data, bench, device):
    (values,) = data.inputs
    if data.structure == "symmetric":
        x = dense(data, values, partial(krn.tensor, device=device))
        data.product_route = "symmetric_update"
        common.charge(data)
        half = bench(update)(Symmetric.empty(len(values), T.f32, device), x)
        common.check(data, half.to_dense().numpy())
        return
    rows = padded_pack(data, device, values)
    common.charge(data)
    result = bench(gram, check_scope=schedule(data))(rows)
    common.check(data, result.numpy())
