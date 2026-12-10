import pytest
import torch
from kbench import setup

from tests.bench.common.py.torch_attention import flash_version


@setup
def check(data, bench, cuda_device):
    if torch.cuda.get_device_capability(cuda_device) != (9, 0):
        pytest.skip("unsupported: this FlashAttention 3 comparison requires Hopper SM90")
    api = pytest.importorskip(
        "flash_attn_3.flash_attn_interface", reason="unsupported: install the upstream hopper package"
    )
    flash_version(data, bench, api)
