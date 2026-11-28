"""Correctness folder F8 in Helion: every byte decoded under the four fp8 families, over 512-code tiles: the 1-D
elementwise form of upstream examples/add.py (revision v1.6.0). On sm_89 and newer, e4m3fn and e5m2 are torch's float8
dtypes, viewed from the bytes and widened by torch's cast, which Helion lowers to Triton's fp8 types. float8e4nv does
not exist below sm_89, so there the closed form of common.py stands in for both casts, in a kernel that takes only the
bytes. It also stands in for the fnuz families on every NVIDIA card, since Helion lowers their dtypes to Triton types
that exist only on AMD targets: the fields of the byte scaled by a power of two built from bits, with each family's own
NaN and infinity codes."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import hold, to_numpy

CONFIG = helion.Config(block_sizes=[512], num_warps=8, _triton_config_enable_fp_fusion=False)


def fields(code: torch.Tensor, mantissa_bits: int, bias: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The exponent field, the mantissa field and the finite value of a code (int32) read with the given widths and
    bias."""
    exponent = (code & 0x7F) >> mantissa_bits
    mantissa = code & ((1 << mantissa_bits) - 1)
    significand = torch.where(exponent == 0, mantissa, mantissa | (1 << mantissa_bits)).to(torch.float32)
    scale = ((torch.clamp(exponent, min=1) - bias - mantissa_bits + 127) << 23).view(torch.float32)
    magnitude = significand * scale
    return exponent, mantissa, torch.where(code >= 0x80, -magnitude, magnitude)


def fnuz(code: torch.Tensor, mantissa_bits: int, bias: int) -> torch.Tensor:
    """An fnuz code: no negative zero, no infinity, and the code 0x80 NaN."""
    _, _, value = fields(code, mantissa_bits, bias)
    return torch.where(code == 0x80, torch.nan, value)


def e4m3fn(code: torch.Tensor) -> torch.Tensor:
    """An e4m3fn code: no infinity, and NaN where the magnitude bits are all ones."""
    _, _, value = fields(code, 3, 7)
    return torch.where((code & 0x7F) == 0x7F, torch.nan, value)


def e5m2(code: torch.Tensor) -> torch.Tensor:
    """An e5m2 code: IEEE-like, with infinities and NaNs in the all-ones exponent."""
    exponent, mantissa, value = fields(code, 2, 15)
    infinity = torch.where(code >= 0x80, -torch.inf, torch.inf)
    return torch.where(exponent == 31, torch.where(mantissa == 0, infinity, torch.nan), value)


@helion.kernel(config=CONFIG)
def decode_cast(codes: torch.Tensor, e4m3: torch.Tensor, e5: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    out = torch.empty([codes.size(0), 4], dtype=torch.float32, device=codes.device)
    for tile in hl.tile(codes.size(0)):
        wide = codes[tile].to(torch.int32)
        out[tile, 0] = e4m3[tile].to(torch.float32)
        out[tile, 1] = fnuz(wide, 3, 8)
        out[tile, 2] = e5[tile].to(torch.float32)
        out[tile, 3] = fnuz(wide, 2, 16)
    return out


@helion.kernel(config=CONFIG)
def decode_bits(codes: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    out = torch.empty([codes.size(0), 4], dtype=torch.float32, device=codes.device)
    for tile in hl.tile(codes.size(0)):
        wide = codes[tile].to(torch.int32)
        out[tile, 0] = e4m3fn(wide)
        out[tile, 1] = fnuz(wide, 3, 8)
        out[tile, 2] = e5m2(wide)
        out[tile, 3] = fnuz(wide, 2, 16)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (codes,) = data.inputs
    held = hold(codes, "cuda")
    if torch.cuda.get_device_capability() >= (8, 9):
        decode, arguments = decode_cast, (held, held.view(torch.float8_e4m3fn), held.view(torch.float8_e5m2))
    else:
        decode, arguments = decode_bits, (held,)
    data.check(to_numpy(bench(decode)(*arguments)))
