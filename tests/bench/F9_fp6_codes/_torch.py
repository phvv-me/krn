"""Correctness folder F9 (fp6 codes) in eager PyTorch: every code of E2M3 and E3M2 decoded to float32 and re-encoded
from that value. torch has no float6 dtype, so the OCP MX closed form stands in for the cast both ways: the decode
scales the code's significand by `torch.ldexp`, and the encode reads with `torch.frexp` the binade of the value raised
to the format's least normal, rounds the value to that binade's quantum with `torch.round` (ties to even) and rebuilds
the code's fields; on CUDA or MPS."""

import pytest
import torch
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

FORMATS = ((2, 3, 1), (3, 2, 3))  # (exponent bits, mantissa bits, bias) of E2M3 and E3M2


def decode(code: torch.Tensor, exponent_bits: int, mantissa_bits: int, bias: int) -> torch.Tensor:
    """The float32 value of each 6-bit code (int32), sign bit first; the code 32 is -0.0."""
    exponent = (code >> mantissa_bits) & ((1 << exponent_bits) - 1)
    mantissa = code & ((1 << mantissa_bits) - 1)
    significand = torch.where(exponent == 0, mantissa, mantissa | (1 << mantissa_bits)).float()
    magnitude = torch.ldexp(significand, (exponent.clamp(min=1) - bias - mantissa_bits).float())
    return torch.where(code >> (exponent_bits + mantissa_bits) == 1, -magnitude, magnitude)


def encode(value: torch.Tensor, exponent_bits: int, mantissa_bits: int, bias: int) -> torch.Tensor:
    """The 6-bit code of each float32 value, rounded to nearest with ties to even within the format's range."""
    binade = torch.frexp(value.abs().clamp(min=2.0 ** (1 - bias))).exponent - 1
    steps = torch.round(torch.ldexp(value.abs(), (mantissa_bits - binade).float())).int()
    magnitude = ((binade + bias - 1) << mantissa_bits) + steps
    return magnitude | (value.signbit().int() << (exponent_bits + mantissa_bits))


def roundtrip(codes: torch.Tensor) -> torch.Tensor:
    wide = codes.int()
    columns = []
    for fields in FORMATS:
        value = decode(wide, *fields)
        columns += [value, encode(value, *fields).float()]
    return torch.stack(columns, dim=1)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (codes,) = data.inputs
    data.check(to_numpy(bench(roundtrip)(hold(codes, name))))
