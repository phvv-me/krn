from functools import partial

import numpy as np
from kbench import setup

import krn
from krn import T, lib
from tests.bench.common.py.block_operands import decode, measure


@setup
def check(data, bench, device):
    tensors, decoders = [], []
    for i, host in enumerate(data.inputs):
        a = host.transpose(1, 2, 0, 3)
        if data.encoded:
            p = data.encoded[i]
            codes, scales, table = (krn.tensor(x, device=device) for x in (p.codes, p.scales, p.table))
            tensor = krn.empty(a.shape, dtype=T.f32, device=device)
            decoders.append(
                partial(decode, codes, scales, table, tensor.reshape(-1), p.bits, p.block, float(p.tensor_scale))
            )
        else:
            tensor = krn.tensor(np.ascontiguousarray(a), device=device)
        tensors.append(tensor)
    result = measure(bench, decoders, lib.attention, *tensors)
    data.check(result.numpy().transpose(2, 0, 1, 3))
