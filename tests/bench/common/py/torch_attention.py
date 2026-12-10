import numpy as np
import pytest
import torch
from kbench.tensors import best_device, hold, to_numpy


def tensors(data, *, flash=False, target=None):
    target = target or best_device()
    if target is None or (flash and target != "cuda"):
        pytest.skip("unsupported: this attention implementation needs a compatible accelerator")
    if flash and data.inputs[0].dtype.name not in ("float16", "bfloat16"):
        pytest.skip("unsupported: the upstream FlashAttention kernel takes float16 or bfloat16 here")
    order = (1, 0, 2, 3) if flash else (1, 2, 0, 3)
    return tuple(hold(np.ascontiguousarray(x.transpose(order)), target) for x in data.inputs)


def wide(fn, q, k, v):
    """Keep attention weights in FP32 through the value product and round the output on device."""
    return fn(q.float(), k.float(), v.float()).to(q.dtype)


def checked(data, result, *, flash=False):
    array = to_numpy(result)
    data.check(array.transpose((1, 0, 2, 3) if flash else (2, 0, 1, 3)))


def flash_version(data, bench, api):
    q, k, v = tensors(data, flash=True)
    fn = api.flash_attn_with_kvcache if data.problem == "flash_decode" else api.flash_attn_func
    with torch.inference_mode():
        checked(data, bench(fn)(q, k, v), flash=True)
