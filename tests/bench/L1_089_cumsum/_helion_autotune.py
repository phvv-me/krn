"""Cumulative sum along each row of a float32 batch with Helion and its default autotuner at effort quick: rows and
columns are tiled, each tile's prefix comes from torch.cumsum (lowered to hl.cumsum) plus the running carry of the
tiles before it. The tile sizes are searched on the first call, outside the timed call. The fp fusion switch has
one choice. At bfloat16, float8_e4m3fn and float4_e2m1fn the input loads narrow and sums in float32 registers, and the
sums store as bfloat16 at bfloat16 and as float32 otherwise, fp4 read as uint8 codes."""

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import EnumFragment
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


# In-process candidates, as Triton's autotuner has them: a subprocess per candidate copies the kb input and runs out of
# memory on a 24 GB card.
@helion.kernel(autotune_effort="quick", autotune_benchmark_subprocess=False)
def cumsum_kernel(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", EnumFragment(choices=(False,)))
    m, n = x.size()
    out = torch.empty_like(x, dtype=torch.bfloat16 if x.dtype == torch.bfloat16 else torch.float32)
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    for tile_m in hl.tile(m, block_size=block_m):
        carry = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            values = _load(x[tile_m, tile_n])
            out[tile_m, tile_n] = _hold(torch.cumsum(values, dim=1) + carry[:, None], out.dtype)
            carry = carry + values.sum(dim=1)
    return out


def cumsum_rows(x: torch.Tensor) -> torch.Tensor:
    return cumsum_kernel(x)


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    with NamedRefusal.triton_fp8(CompilationError):
        y = bench(cumsum_rows)(hold(x, "cuda"))
    data.check(to_numpy(y))
