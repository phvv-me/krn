"""Correctness folder F9 (fp4 pairs) in Triton: each byte's two E2M1 codes, low nibble first, decoded by the OCP MX
closed form in integer and float32 arithmetic: the mantissa scaled by a power of two built from the exponent field's
bits, and the sign bit negating it (code 8 is -0.0). PTX's packed decode, `cvt.rn.f16x2.e2m1x2` through
`tl.inline_asm_elementwise`, needs sm_100a or newer, so the closed form stands in for it on older cards. One byte per
lane and 1024 lanes per program, the elementwise kernel of the Triton vector-add tutorial
(python/tutorials/01-vector-add.py, revision v3.9.0); each lane writes its row of two columns."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

BLOCK = 1024


@triton.jit
def _e2m1(code):
    """The value of a 4-bit E2M1 code: sign in bit 3, exponent in bits 1 and 2, mantissa in bit 0."""
    exponent = (code >> 1) & 3
    mantissa = (code & 1).to(tl.float32)
    scale = ((exponent + 125) << 23).to(tl.float32, bitcast=True)
    magnitude = tl.where(exponent == 0, 0.5 * mantissa, (2.0 + mantissa) * scale)
    return tl.where(code >= 8, -magnitude, magnitude)


@triton.jit
def decode_kernel(out_ptr, codes_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    byte = tl.load(codes_ptr + offsets, mask=mask).to(tl.int32)
    row = out_ptr + offsets * 2
    tl.store(row, _e2m1(byte & 15), mask=mask)
    tl.store(row + 1, _e2m1(byte >> 4), mask=mask)


def decode_pairs(codes: torch.Tensor) -> torch.Tensor:
    n = codes.numel()
    out = torch.empty((n, 2), dtype=torch.float32, device=codes.device)
    decode_kernel[(triton.cdiv(n, BLOCK),)](out, codes, n, BLOCK=BLOCK)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (codes,) = data.inputs
    data.check(to_numpy(bench(decode_pairs)(hold(codes, "cuda"))))
