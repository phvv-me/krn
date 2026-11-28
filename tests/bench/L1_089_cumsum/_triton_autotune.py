"""KernelBench level 1, problem 89 in Triton with autotuning: the cumulative sum along each row. When the rows alone
fill the card, a program scans ROWS rows at once: each row is read in BLOCK-column blocks, the block is scanned with
tl.cumsum, and a per-row carry (the running sum of the earlier blocks) is added before the store. When there are too
few rows (one row of a million would scan 1024 blocks in one program), each row is cut into chunks: the first kernel
sums each chunk, and the second scans its chunk from the sum of the chunks before it, the reduce-then-scan of
Merrill and Garland ("Single-pass Parallel Prefix Scan with Decoupled Look-back", NVIDIA NVR-2016-002) without the
look-back, so each value is read twice and written once. The chunk count is chosen on the host from the row count and
length, at most 256. The rows per program, the block width, the warp count and the pipeline depth are tuned, keyed by
the row length (and the chunk length when split) and the tensor dtypes, so each number type tunes once, outside the
timed call. The sums return bfloat16 at bf16 and float32 for float32, fp8 and fp4 inputs, fp4 decoded in the
kernel."""

from functools import cache

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.plugin import NamedRefusal
from kbench.tensors import hold, to_numpy
from triton.compiler.errors import CompilationError

CONFIGS = [
    triton.Config({"ROWS": r, "BLOCK": b}, num_warps=w, num_stages=s)
    for r in (1, 2, 4, 8) for b in (256, 512, 1024, 2048, 4096) for w in (4, 8) for s in (1, 2, 3)
]  # fmt: skip
SPLIT_CONFIGS = [triton.Config({"BLOCK": b}, num_warps=w) for b in (1024, 2048, 4096) for w in (4, 8)]
CHUNKS = 256
GRAIN = 4096  # the largest split block, so every chunk is a whole number of blocks in every config
WAVES = 8  # programs per SM the split aims for


@cache
def _chunks(batch: int, length: int) -> tuple[int, int]:
    """The chunk count and chunk length of a row, a count of 1 when the rows alone fill WAVES programs per streaming
    multiprocessor of the current device; worked out once per shape so a call pays a lookup, not the arithmetic."""
    programs = WAVES * torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    chunks = min(
        CHUNKS,
        triton.next_power_of_2(triton.cdiv(programs, batch)),
        triton.next_power_of_2(triton.cdiv(length, GRAIN)),
    )
    return chunks, triton.cdiv(length, chunks * GRAIN) * GRAIN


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
def _load(ptr, mask, FP4: tl.constexpr):
    """The float32 values at `ptr`, zero where `mask` fails, with fp4 codes decoded first. A masked lane reads zero,
    so it adds nothing to the carry."""
    raw = tl.load(ptr, mask=mask, other=0.0)
    value = raw.to(tl.float32)
    if FP4:
        value = _fp4_value(raw)
    return value


@triton.autotune(configs=CONFIGS, key=["length"])
@triton.jit
def cumsum_kernel(y_ptr, x_ptr, batch, length, ROWS: tl.constexpr, BLOCK: tl.constexpr, FP4: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK)
    row_base = rows[:, None].to(tl.int64) * length  # 2**31 elements and more fit in int64
    row_mask = rows[:, None] < batch
    carry = tl.zeros([ROWS], dtype=tl.float32)
    for start in range(0, length, BLOCK):
        offsets = row_base + (start + cols)[None, :]
        mask = row_mask & (start + cols[None, :] < length)
        x = _load(x_ptr + offsets, mask, FP4)
        tl.store(y_ptr + offsets, (tl.cumsum(x, 1) + carry[:, None]).to(y_ptr.dtype.element_ty), mask=mask)
        carry += tl.sum(x, 1)


@triton.autotune(configs=SPLIT_CONFIGS, key=["length", "CHUNK"])
@triton.jit
def _chunk_sums(
    sums_ptr, x_ptr, length, CHUNK: tl.constexpr, CHUNKS: tl.constexpr, BLOCK: tl.constexpr, FP4: tl.constexpr
):
    row = tl.program_id(0) // CHUNKS
    part = tl.program_id(0) % CHUNKS
    base = x_ptr + row.to(tl.int64) * length
    lo = part * CHUNK
    hi = tl.minimum(lo + CHUNK, length)
    cols = tl.arange(0, BLOCK)
    total = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(lo, hi, BLOCK):
        total += _load(base + start + cols, start + cols < hi, FP4)
    tl.store(sums_ptr + row * CHUNKS + part, tl.sum(total, 0))


@triton.autotune(configs=SPLIT_CONFIGS, key=["length", "CHUNK"])
@triton.jit
def _chunk_scan(
    y_ptr, x_ptr, sums_ptr, length, CHUNK: tl.constexpr, CHUNKS: tl.constexpr, BLOCK: tl.constexpr, FP4: tl.constexpr
):
    row = tl.program_id(0) // CHUNKS
    part = tl.program_id(0) % CHUNKS
    offset = row.to(tl.int64) * length
    parts = tl.arange(0, CHUNKS)
    carry = tl.sum(tl.load(sums_ptr + row * CHUNKS + parts, mask=parts < part, other=0.0), 0)
    lo = part * CHUNK
    hi = tl.minimum(lo + CHUNK, length)
    cols = tl.arange(0, BLOCK)
    for start in range(lo, hi, BLOCK):
        mask = start + cols < hi
        x = _load(x_ptr + offset + start + cols, mask, FP4)
        tl.store(y_ptr + offset + start + cols, (tl.cumsum(x, 0) + carry).to(y_ptr.dtype.element_ty), mask=mask)
        carry += tl.sum(x, 0)


def cumsum_rows(x: torch.Tensor) -> torch.Tensor:
    batch, length = x.shape
    fp4 = x.dtype == torch.uint8
    y = torch.empty(x.shape, device=x.device, dtype=torch.bfloat16 if x.dtype == torch.bfloat16 else torch.float32)
    chunks, chunk = _chunks(batch, length)
    if chunks == 1:
        cumsum_kernel[lambda meta: (triton.cdiv(batch, meta["ROWS"]),)](y, x, batch, length, FP4=fp4)
        return y
    sums = torch.empty((batch, chunks), device=x.device, dtype=torch.float32)
    _chunk_sums[(batch * chunks,)](sums, x, length, CHUNK=chunk, CHUNKS=chunks, FP4=fp4)
    _chunk_scan[(batch * chunks,)](y, x, sums, length, CHUNK=chunk, CHUNKS=chunks, FP4=fp4)
    return y


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    with NamedRefusal.triton_fp8(CompilationError):
        y = bench(cumsum_rows)(hold(x, "cuda"))
    data.check(to_numpy(y))
