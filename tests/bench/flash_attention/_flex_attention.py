from functools import partial

import pytest
import torch
from kbench import setup
from torch.nn.attention.flex_attention import FlexKernelOptions, flex_attention

from tests.bench.common.py.torch_attention import checked, tensors, wide


@setup
@pytest.mark.usefixtures("cuda_device")
def check(data, bench):
    options: FlexKernelOptions = {"BACKEND": "TRITON_DECODE" if data.problem == "flash_decode" else "TRITON"}
    attention = partial(flex_attention, kernel_options=options)
    fn = partial(wide, attention) if data.inputs[0].dtype.name == "bfloat16" else attention
    run = torch.inference_mode()(torch.compile(fn, fullgraph=True))
    operands = tensors(data)
    run(*operands)
    checked(data, bench(run)(*operands))
