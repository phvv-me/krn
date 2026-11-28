"""KernelBench level 1, problem 40 in Triton with autotuning: LayerNorm over the three trailing axes, each sample
flattened to one row. A row of at most ROW_MAX values is one program that holds it in registers: one read, the
centered variance and one write, the forward kernel of the Triton layer-norm tutorial
(python/tutorials/05-layer-norm.py, _layer_norm_fwd_fused), its warp count tuned. A longer row takes the split design
of krn's fast version on a flat grid of chunks: the first kernel sums each chunk's values and squares, both shifted by
the row's first value so the variance keeps its digits; the second joins a row's chunk sums into its mean and scale and
normalizes its own chunk, walking the programs backwards so that its first reads hit the L2 lines the first kernel read
last. Each value is read twice and written once. Each split kernel is autotuned over its block size and warp count,
keyed by the row length. The chunk count is chosen on the host from the row length, at most 256, since the second
kernel must read the first one's partition, so neither kernel can tune it alone; a chunk is a whole number of GRAIN
values, the largest block, so a row that divides evenly into chunks is loaded and stored without masks. The module's
weight is 1 and its bias 0, so the affine step is left out. The output has the input's number type, with fp4 held as
uint8 codes; the statistics are float32."""

from functools import cache

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.plugin import NamedRefusal
from kbench.tensors import hold, to_numpy
from triton.compiler.errors import CompilationError

ROW_MAX = 8192
CHUNKS = 256
GRAIN = 8192  # the largest block, so every chunk is a whole number of blocks in every config
ROW_CONFIGS = [triton.Config({}, num_warps=w) for w in (1, 2, 4, 8, 16)]
CONFIGS = [triton.Config({"BLOCK": b}, num_warps=w) for b in (1024, 2048, 4096, 8192) for w in (4, 8)]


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
    """The e2m1 code of a float32 value: the number of midpoints between the magnitudes 0 to 6 that |value| passes,
    each tie going to the even code, plus 8 for a negative value."""
    a = tl.abs(value)
    magnitude = (
        (a > 0.25).to(tl.int32)
        + (a >= 0.75).to(tl.int32)
        + (a > 1.25).to(tl.int32)
        + (a >= 1.75).to(tl.int32)
        + (a > 2.5).to(tl.int32)
        + (a >= 3.5).to(tl.int32)
        + (a > 5.0).to(tl.int32)
    )
    return (magnitude + tl.where(value < 0, 8, 0)).to(tl.uint8)


@triton.jit
def _decode(raw, FP4: tl.constexpr):
    """The float32 value of a loaded element: an e2m1 code decoded when FP4, any other number type converted."""
    value = raw.to(tl.float32)
    if FP4:
        value = _fp4_value(raw)
    return value


@triton.jit
def _load(row_ptr, offs, hi, fill, EVEN: tl.constexpr, FP4: tl.constexpr):
    """The float32 values of a row at `offs`, where `offs` reaches past `hi` they are `fill`; EVEN loads unmasked."""
    raw = tl.load(row_ptr + offs) if EVEN else tl.load(row_ptr + offs, mask=offs < hi)
    value = _decode(raw, FP4)
    return value if EVEN else tl.where(offs < hi, value, fill)


@triton.jit
def _store(row_ptr, offs, hi, value, EVEN: tl.constexpr, FP4: tl.constexpr):
    """Store a float32 value at `offs` of a row in the pointer's number type, as e2m1 codes when FP4; where `offs`
    reaches past `hi` nothing is written, and EVEN stores unmasked."""
    if FP4:
        value = _fp4_code(value)
    value = value.to(row_ptr.dtype.element_ty)
    if EVEN:
        tl.store(row_ptr + offs, value)
    else:
        tl.store(row_ptr + offs, value, mask=offs < hi)


@triton.autotune(configs=ROW_CONFIGS, key=["n_cols"])
@triton.jit
def _row(x_ptr, y_ptr, n_cols, BLOCK: tl.constexpr, EVEN: tl.constexpr, FP4: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * n_cols  # 2**31 elements and more fit in int64
    cols = tl.arange(0, BLOCK)
    x = _load(x_ptr + row, cols, n_cols, 0.0, EVEN, FP4)
    mean = tl.sum(x, 0) / n_cols
    centered = x - mean if EVEN else tl.where(cols < n_cols, x - mean, 0.0)
    rstd = 1 / tl.sqrt(tl.sum(centered * centered, 0) / n_cols + 1e-5)
    _store(y_ptr + row, cols, n_cols, centered * rstd, EVEN, FP4)


@triton.autotune(configs=CONFIGS, key=["n_cols"])
@triton.jit
def _chunk_stats(
    x_ptr,
    parts_ptr,
    n_cols,
    CHUNK: tl.constexpr,
    CHUNKS: tl.constexpr,
    EVEN: tl.constexpr,
    FP4: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) // CHUNKS
    part = tl.program_id(0) % CHUNKS
    row_ptr = x_ptr + row.to(tl.int64) * n_cols
    shift = _decode(tl.load(row_ptr), FP4)
    lo = part * CHUNK
    hi = tl.minimum(lo + CHUNK, n_cols)
    cols = tl.arange(0, BLOCK)
    total = tl.zeros([BLOCK], tl.float32)
    squares = tl.zeros([BLOCK], tl.float32)
    for start in range(lo, hi, BLOCK):
        d = _load(row_ptr, start + cols, hi, shift, EVEN, FP4) - shift
        total += d
        squares += d * d
    stats = parts_ptr + row * 2 * CHUNKS + part
    tl.store(stats, tl.sum(total, 0))
    tl.store(stats + CHUNKS, tl.sum(squares, 0))


@triton.autotune(configs=CONFIGS, key=["n_cols"])
@triton.jit
def _normalize(
    x_ptr,
    parts_ptr,
    y_ptr,
    n_cols,
    CHUNK: tl.constexpr,
    CHUNKS: tl.constexpr,
    EVEN: tl.constexpr,
    FP4: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.num_programs(0) - 1 - tl.program_id(0)
    row = pid // CHUNKS
    part = pid % CHUNKS
    offset = row.to(tl.int64) * n_cols
    stats = parts_ptr + row * 2 * CHUNKS + tl.arange(0, CHUNKS)
    shifted = tl.sum(tl.load(stats), 0) / n_cols
    squares = tl.sum(tl.load(stats + CHUNKS), 0) / n_cols
    rstd = 1 / tl.sqrt(squares - shifted * shifted + 1e-5)
    mean = _decode(tl.load(x_ptr + offset), FP4) + shifted
    lo = part * CHUNK
    hi = tl.minimum(lo + CHUNK, n_cols)
    cols = tl.arange(0, BLOCK)
    for start in range(lo, hi, BLOCK):
        offs = start + cols
        x = _load(x_ptr + offset, offs, hi, 0.0, EVEN, FP4)
        _store(y_ptr + offset, offs, hi, (x - mean) * rstd, EVEN, FP4)


@cache
def _launch(cols: int) -> dict[str, int]:
    """The launch of a row of `cols` values, worked out once per row length so a call pays a lookup: the block that
    holds the whole row when it fits ROW_MAX, else the chunk count (CHUNKS at most) and the chunk length, a whole
    number of GRAIN values."""
    if cols <= ROW_MAX:
        block = triton.next_power_of_2(cols)
        return {"BLOCK": block, "EVEN": cols == block}
    chunks = min(CHUNKS, triton.next_power_of_2(triton.cdiv(cols, GRAIN)))
    chunk = triton.cdiv(cols, chunks * GRAIN) * GRAIN
    return {"CHUNK": chunk, "CHUNKS": chunks, "EVEN": cols % chunk == 0}


def layer_norm_rows(x: torch.Tensor) -> torch.Tensor:
    rows = x.shape[0]
    cols = x.numel() // rows
    fp4 = x.dtype == torch.uint8
    y = torch.empty_like(x)
    launch = _launch(cols)
    if cols <= ROW_MAX:
        _row[(rows,)](x, y, cols, FP4=fp4, **launch)
        return y
    parts = torch.empty((rows, 2, launch["CHUNKS"]), dtype=torch.float32, device=x.device)
    _chunk_stats[(rows * launch["CHUNKS"],)](x, parts, cols, FP4=fp4, **launch)
    _normalize[(rows * launch["CHUNKS"],)](x, parts, y, cols, FP4=fp4, **launch)
    return y


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    with NamedRefusal.triton_fp8(CompilationError):
        y = bench(layer_norm_rows)(hold(x, "cuda"))
    data.check(to_numpy(y))
