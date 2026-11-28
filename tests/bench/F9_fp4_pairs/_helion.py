"""Correctness folder F9 (fp4 pairs) in Helion: each byte's two E2M1 codes, low nibble first, decoded by the OCP MX
closed form in integer arithmetic (twice the magnitude is the mantissa, or 2 + mantissa shifted by the exponent field
minus one) and halved in float32, the sign bit negating it (code 8 is -0.0). Helion's own packed decode,
`hl.float4_e2m1fn_x2_to_float32`, is PTX's `cvt.rn.f16x2.e2m1x2`, which needs sm_100a or newer, so the closed form
stands in for it on older cards. 512-byte tiles, the 1-D elementwise form of upstream examples/add.py (revision
v1.6.0), each tile writing its rows of two columns."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import hold, to_numpy


def e2m1(code: torch.Tensor) -> torch.Tensor:
    """The value of a 4-bit E2M1 code (int32): sign in bit 3, exponent in bits 1 and 2, mantissa in bit 0."""
    exponent, mantissa = (code >> 1) & 3, code & 1
    doubled = torch.where(exponent == 0, mantissa, ((2 + mantissa) << exponent) >> 1).to(torch.float32)
    return torch.where(code >= 8, -0.5 * doubled, 0.5 * doubled)


@helion.kernel(config=helion.Config(block_sizes=[512], num_warps=8, _triton_config_enable_fp_fusion=False))
def decode_pairs(codes: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    out = torch.empty([codes.size(0), 2], dtype=torch.float32, device=codes.device)
    for tile in hl.tile(codes.size(0)):
        byte = codes[tile].to(torch.int32)
        out[tile, 0] = e2m1(byte & 15)
        out[tile, 1] = e2m1(byte >> 4)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (codes,) = data.inputs
    data.check(to_numpy(bench(decode_pairs)(hold(codes, "cuda"))))
