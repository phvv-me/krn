"""Correctness folder F9 (fp6 codes) in Helion: every code of E2M3 and E3M2 decoded to float32 and re-encoded from that
value, over 512-code tiles: the 1-D elementwise form of upstream examples/add.py (revision v1.6.0). Helion has no
float6 type, so the OCP MX closed form stands in for the cast both ways, with bitcast views of float32 where torch
would use `torch.ldexp` and `torch.frexp`, which Helion cannot lower: the decode scales the code's significand by a
power of two built from its bits, and the encode reads the binade of the value raised to the format's least normal
from its exponent field, rounds the value to that binade's quantum with `torch.round` (ties to even) and rebuilds the
code's fields."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import hold, to_numpy


def power_of_two(exponent: torch.Tensor) -> torch.Tensor:
    """2^exponent as float32, from its bits, for a normal exponent (int32)."""
    return ((exponent + 127) << 23).view(torch.float32)


def decode(code: torch.Tensor, exponent_bits: int, mantissa_bits: int, bias: int) -> torch.Tensor:
    """The float32 value of each 6-bit code (int32), sign bit first; the code 32 is -0.0."""
    exponent = (code >> mantissa_bits) & ((1 << exponent_bits) - 1)
    mantissa = code & ((1 << mantissa_bits) - 1)
    significand = torch.where(exponent == 0, mantissa, mantissa | (1 << mantissa_bits)).to(torch.float32)
    magnitude = significand * power_of_two(torch.clamp(exponent, min=1) - bias - mantissa_bits)
    return torch.where(code >> (exponent_bits + mantissa_bits) == 1, -magnitude, magnitude)


def encode(value: torch.Tensor, exponent_bits: int, mantissa_bits: int, bias: int) -> torch.Tensor:
    """The 6-bit code of each float32 value, rounded to nearest with ties to even within the format's range."""
    least = torch.clamp(torch.abs(value), min=2.0 ** (1 - bias))
    binade = ((least.view(torch.int32) >> 23) & 0xFF) - 127
    steps = torch.round(torch.abs(value) * power_of_two(mantissa_bits - binade)).to(torch.int32)
    magnitude = ((binade + bias - 1) << mantissa_bits) + steps
    return magnitude | (torch.signbit(value).to(torch.int32) << (exponent_bits + mantissa_bits))


@helion.kernel(config=helion.Config(block_sizes=[512], num_warps=8, _triton_config_enable_fp_fusion=False))
def roundtrip(codes: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    out = torch.empty([codes.size(0), 4], dtype=torch.float32, device=codes.device)
    for tile in hl.tile(codes.size(0)):
        code = codes[tile].to(torch.int32)
        e2m3 = decode(code, 2, 3, 1)
        e3m2 = decode(code, 3, 2, 3)
        out[tile, 0] = e2m3
        out[tile, 1] = encode(e2m3, 2, 3, 1).to(torch.float32)
        out[tile, 2] = e3m2
        out[tile, 3] = encode(e3m2, 3, 2, 3).to(torch.float32)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (codes,) = data.inputs
    data.check(to_numpy(bench(roundtrip)(hold(codes, "cuda"))))
