"""Standalone FlashAttention 4 on groups of queries sharing compressed support."""

from importlib import import_module

import pytest
import torch
import torch.nn.functional as F
from kbench import setup
from kbench.plugin import NamedRefusal
from kbench.tensors import hold, to_numpy
from packed_rows import check_output

from tests.bench.common.py.torch_groups import gather, grouped, pack

from . import common


def attend(q, k, v, plan, flash):
    width = q.shape[-1]
    if padding := -width % 8:
        q, k, v = (F.pad(x, (0, padding)) for x in (q, k, v))

    def stripe(query, kv, index, layout, scale):
        unit, length, _, _ = layout
        if not length:
            return torch.zeros_like(query)
        keys, values = (gather(x, index, unit, len(query), length).transpose(1, 2) for x in kv)
        result = flash(query.transpose(1, 2), keys, values, softmax_scale=scale)
        return (result[0] if isinstance(result, tuple) else result).transpose(1, 2)

    return grouped(q, k, v, plan, width**-0.5, stripe)[:, :width]


@setup
@pytest.mark.usefixtures("cuda_device")
def check(data, bench):
    support, q, k, v = data.inputs
    if data.params.get("window"):
        raise NamedRefusal("Grouped FlashAttention requires unmodified scores and support")
    if q.dtype.name not in ("float16", "bfloat16") or q.shape[-1] > 128:
        raise NamedRefusal("This FlashAttention 4 comparison covers FP16 and BF16 widths up to 128")
    if torch.cuda.get_device_capability()[0] not in (9, 10, 11, 12):
        raise NamedRefusal("FlashAttention 4 needs Hopper or Blackwell here")
    try:
        flash = import_module("flash_attn.cute").flash_attn_func
    except ModuleNotFoundError as exc:
        if exc.name not in ("flash_attn", "flash_attn.cute"):
            raise
        raise NamedRefusal("FlashAttention 4 requires the krn-cute environment") from exc
    plan = pack(data, support, "flash_attn4_grouped")
    inputs = [hold(x, "cuda") for x in (q, k, v)]
    common.charge(data)
    check_output(data, to_numpy(bench(attend)(*inputs, plan, flash)))
