"""Exact GELU, x * Phi(x) with erf, in float32 with Helion: the input viewed flat in 16384-element tiles, so a short row
leaves no lane idle, the 1-D elementwise form of upstream examples/add.py; the ragged last tile is masked by the
compiler, FMA contraction off. At bfloat16, float8_e4m3fn and float4_e2m1fn the input loads narrow, computes in float32
registers and stores in its own type, with fp4 held as uint8 codes."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.plugin import NamedRefusal
from kbench.tensors import hold, to_numpy
from triton.compiler.errors import CompilationError


def _fp4_value(code: torch.Tensor) -> torch.Tensor:
    """The float32 value of an e2m1 code, built as bits: sign in bit 3, exponent in bits 1-2, mantissa in bit 0."""
    c = code.to(torch.int32)
    e = (c >> 1) & 3
    m = c & 1
    bits = torch.where(e == 0, m * 0x3F000000, ((e + 126) << 23) | (m << 22)) | ((c & 8) << 28)
    return bits.view(torch.float32)


def _fp4_code(value: torch.Tensor) -> torch.Tensor:
    """The e2m1 code of float32 values: the midpoints |value| passes, ties to the even code, plus the sign bit."""
    a = value.abs()
    magnitude = (
        (a > 0.25).to(torch.uint8)
        + (a >= 0.75).to(torch.uint8)
        + (a > 1.25).to(torch.uint8)
        + (a >= 1.75).to(torch.uint8)
        + (a > 2.5).to(torch.uint8)
        + (a >= 3.5).to(torch.uint8)
        + (a > 5.0).to(torch.uint8)
    )
    return magnitude + (value < 0).to(torch.uint8) * 8


def _load(values: torch.Tensor) -> torch.Tensor:
    """The float32 values of a tile held as bfloat16, float8_e4m3fn or fp4 codes."""
    if values.dtype == torch.uint8:
        return _fp4_value(values)
    return values.to(torch.float32)


def _hold(values: torch.Tensor, held: torch.dtype) -> torch.Tensor:
    """The float32 values held in the number type `held`, fp4 as its uint8 codes."""
    if held == torch.uint8:
        return _fp4_code(values)
    return values.to(held)


@helion.kernel(config=helion.Config(block_sizes=[16384], num_warps=8, _triton_config_enable_fp_fusion=False))
def gelu_kernel(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        v = _load(x[tile])
        out[tile] = _hold(0.5 * v * (1.0 + torch.erf(v * 0.7071067811865476)), x.dtype)
    return out


def gelu(x: torch.Tensor) -> torch.Tensor:
    return gelu_kernel(x.view(-1)).view(x.shape)


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    with NamedRefusal.triton_fp8(CompilationError):
        y = bench(gelu)(hold(x, "cuda"))
    data.check(to_numpy(y))
