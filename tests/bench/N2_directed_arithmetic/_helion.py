"""Correctness folder N2 (directed arithmetic) in Helion: float32 add and multiply of every pair rounded toward minus
infinity, plus infinity and zero by PTX's directed instructions (`add.rm.f32`, `add.rp.f32`, `add.rz.f32` and the
`mul` forms) through `hl.inline_asm_elementwise`, since torch's operators carry no rounding mode. 512-pair tiles, the
1-D elementwise form of upstream examples/add.py (revision v1.6.0), each tile writing its rows of six columns."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[512], num_warps=8, _triton_config_enable_fp_fusion=False))
def directed(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    out = torch.empty([a.size(0), 6], dtype=torch.float32, device=a.device)
    for tile in hl.tile(a.size(0)):
        x, y = a[tile], b[tile]
        out[tile, 0] = hl.inline_asm_elementwise("add.rm.f32 $0, $1, $2;", "=f,f,f", [x, y], torch.float32, True, 1)
        out[tile, 1] = hl.inline_asm_elementwise("add.rp.f32 $0, $1, $2;", "=f,f,f", [x, y], torch.float32, True, 1)
        out[tile, 2] = hl.inline_asm_elementwise("add.rz.f32 $0, $1, $2;", "=f,f,f", [x, y], torch.float32, True, 1)
        out[tile, 3] = hl.inline_asm_elementwise("mul.rm.f32 $0, $1, $2;", "=f,f,f", [x, y], torch.float32, True, 1)
        out[tile, 4] = hl.inline_asm_elementwise("mul.rp.f32 $0, $1, $2;", "=f,f,f", [x, y], torch.float32, True, 1)
        out[tile, 5] = hl.inline_asm_elementwise("mul.rz.f32 $0, $1, $2;", "=f,f,f", [x, y], torch.float32, True, 1)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    a, b = (hold(x, "cuda") for x in data.inputs)
    data.check(to_numpy(bench(directed)(a, b)))
