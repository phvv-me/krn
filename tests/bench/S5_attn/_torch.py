"""Batch queries sharing compressed support and gather current K and V on every call."""

import pytest
import torch
import torch.nn.functional as F
from kbench import setup
from kbench.marker import preparation
from kbench.tensors import hold, to_numpy
from packed_rows import check_output
from torch.nn.attention import SDPBackend, sdpa_kernel

from tests.bench.common.py.torch_groups import gather
from tests.bench.common.py.torch_groups import grouped as run_groups
from tests.bench.common.py.torch_groups import pack as packed_mask

from . import common


@preparation
def pack(data, support):
    return packed_mask(data, support, "torch_efficient_f32")


def grouped(q, k, v, plan, scale):
    return run_groups(q, k, v, plan, scale, stripe)


def window_bias(query, index, unit, window, group):
    """Generate additive bias in packed key order, including partial blocks."""
    batch, _, height, _ = query.shape
    offset, period = group
    start = (torch.arange(batch, device=index.device) * period + offset) * height
    row = start[:, None] + torch.arange(height, device=index.device)
    keys = index.view(batch, -1, 1) * unit + torch.arange(unit, device=index.device)
    column = keys.view(batch, 1, -1)
    distance = row[:, :, None] - column
    keep = (distance >= 0) & ((distance < window) | (column < 4))
    bias = (-distance.to(query.dtype) / window).masked_fill_(~keep, -torch.inf)
    return bias.unsqueeze(1)


def stripe(query, kv, index, layout, scale):
    k, v = kv
    unit, length, window, group = layout
    if not length:
        return torch.zeros_like(query)
    keys = gather(k, index, unit, query.shape[0], length)
    values = gather(v, index, unit, query.shape[0], length)
    bias = window_bias(query, index, unit, window, group) if window else None
    return F.scaled_dot_product_attention(query, keys, values, attn_mask=bias, scale=scale)


def attend(q, k, v, plan):
    width = q.shape[-1]
    padding = -width % 4
    query, keys, values = (F.pad(x, (0, padding)).float() if padding else x.float() for x in (q, k, v))
    out = grouped(query, keys, values, plan, width**-0.5)
    return out[:, :width].to(q.dtype)


@pytest.fixture
def efficient():
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        yield


@setup
@pytest.mark.usefixtures("cuda_device", "efficient")
def check(data, bench):
    support, q, k, v = data.inputs
    plan = pack(data, support)
    inputs = [hold(x, "cuda") for x in (q, k, v)]
    common.charge(data)
    check_output(data, to_numpy(bench(attend)(*inputs, plan)))


if __name__ == "__main__":
    from .diagnose import Probe

    Probe(pack, attend, grouped).run()
