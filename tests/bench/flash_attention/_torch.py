from functools import partial

import torch.nn.functional as F
from kbench import setup

from tests.bench.common.py.torch_attention import checked, tensors, wide


def sdpa(q, k, v):
    return F.scaled_dot_product_attention(q, k, v)


@setup
def check(data, bench, device):
    target = "cpu"
    if device.kind == "gpu":
        target = "mps" if device.target.vendor == "apple" else f"cuda:{device.ordinal or 0}"
    dtype = data.inputs[0].dtype.name
    widen = (target == "cpu" and dtype != "float32") or (target.startswith("cuda") and dtype == "bfloat16")
    run = partial(wide, sdpa) if widen else sdpa
    checked(data, bench(run)(*tensors(data, target=target)))
