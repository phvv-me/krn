"""KernelBench level 1, problem 26 in Triton with autotuning: the exact GELU, x * Phi(x) with erf. The elementwise
kernel of the Triton vector-add tutorial with the erf body, one contiguous BLOCK per program, tuned over the block
size and warp count. Triton keys the tuning by the element count and the tensor dtypes, so each number type and size
tunes once, outside the timed call. The output has the input's number type, with fp4 held as uint8 codes; the math is
float32."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.plugin import NamedRefusal
from kbench.tensors import hold, to_numpy
from triton.compiler.errors import CompilationError

CONFIGS = [triton.Config({"BLOCK": b}, num_warps=w) for b in (1024, 2048, 4096, 8192, 16384) for w in (2, 4, 8, 16)]


@triton.jit
def _fp4_value(code):
    """The value of an e2m1 code: sign in bit 3, exponent in bits 1-2 and mantissa in bit 0 of the low nibble."""
    c = code.to(tl.int32) & 15
    e = (c >> 1) & 3
    m = (c & 1).to(tl.float32)
    scale = ((e + 125) << 23).to(tl.float32, bitcast=True)
    magnitude = tl.where(e == 0, 0.5 * m, (2.0 + m) * scale)
    return tl.where(c >= 8, -magnitude, magnitude)


@triton.jit
def _fp4_code(value):
    """The e2m1 code of a float32 value: the count of the seven midpoints below its magnitude, ties to the even code,
    plus 8 when negative. The count is summed in float32, which keeps it off the integer pipe, and a magnitude past 6
    passes all seven midpoints, so it saturates at 6 by itself."""
    a = tl.abs(value)
    magnitude = (
        (a > 0.25).to(tl.float32)
        + (a >= 0.75).to(tl.float32)
        + (a > 1.25).to(tl.float32)
        + (a >= 1.75).to(tl.float32)
        + (a > 2.5).to(tl.float32)
        + (a >= 3.5).to(tl.float32)
        + (a > 5.0).to(tl.float32)
    )
    return (magnitude + tl.where(value < 0, 8.0, 0.0)).to(tl.uint8)


@triton.jit
def _load(ptr, mask, FP4: tl.constexpr):
    """The float32 values at `ptr`, zero where `mask` fails, with fp4 codes decoded first. Masked lanes are never
    stored, so they need no fill value."""
    raw = tl.load(ptr, mask=mask, other=0.0)
    value = raw.to(tl.float32)
    if FP4:
        value = _fp4_value(raw)
    return value


@triton.jit
def _store(ptr, value, mask, FP4: tl.constexpr):
    """Store a float32 value at `ptr` in the pointer's number type, as e2m1 codes when fp4."""
    if FP4:
        tl.store(ptr, _fp4_code(value), mask=mask)
    else:
        tl.store(ptr, value.to(ptr.dtype.element_ty), mask=mask)


@triton.autotune(configs=CONFIGS, key=["n_elements"])
@triton.jit
def gelu_kernel(y_ptr, x_ptr, n_elements, BLOCK: tl.constexpr, FP4: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)  # 2**31 elements and more fit in int64
    mask = offsets < n_elements
    x = _load(x_ptr + offsets, mask, FP4)
    _store(y_ptr + offsets, 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865476)), mask, FP4)


def gelu(x: torch.Tensor) -> torch.Tensor:
    n = x.numel()
    y = torch.empty_like(x)
    gelu_kernel[lambda meta: (triton.cdiv(n, meta["BLOCK"]),)](y, x, n, FP4=x.dtype == torch.uint8)
    return y


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    with NamedRefusal.triton_fp8(CompilationError):
        y = bench(gelu)(hold(x, "cuda"))
    data.check(to_numpy(y))
