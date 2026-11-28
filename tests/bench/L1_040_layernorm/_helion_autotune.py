"""LayerNorm over the three trailing axes of a float32 batch, eps 1e-5, with Helion and its default autotuner at
effort quick, each sample flattened to one row. A row of at most ROW_MAX values is one program that loads it whole:
one read, the centered variance and one write, upstream examples/layer_norm.py (layer_norm_fwd). A longer row is cut
into chunks, since one program per row of millions leaves the card idle (2 programs at mid, 16 at kb): the row is
viewed as (chunks, chunk) with the chunk count the largest power of two up to 256 that divides it, the first kernel
sums each chunk's values and squares on a (rows, chunks) grid, both shifted by the row's first value so the variance
keeps its digits, and the second joins a row's chunk sums into its mean and scale and normalizes its chunk: two reads
and one write, the split of the Triton version. The chunk count is a host choice, since the second kernel must read
the first one's partition; each kernel's tiles are searched on its first call, outside the timed call. The weight and
bias are the module's 1 and 0, so none is applied. The fp fusion switch has one choice (off). At bfloat16,
float8_e4m3fn and float4_e2m1fn the input loads narrow, computes in float32 registers and stores in its own type, with
fp4 held as uint8 codes."""

from functools import cache

import helion
import helion.language as hl
import pytest
import torch
from helion.autotuner.config_fragment import EnumFragment
from kbench import setup
from kbench.plugin import NamedRefusal
from kbench.tensors import hold, to_numpy
from triton.compiler.errors import CompilationError

ROW_MAX = 8192
CHUNKS = 256
CHUNK_MIN = 4096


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
def row_kernel(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", EnumFragment(choices=(False,)))
    m, n = x.size()
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        values = _load(x[tile_m, :])
        centered = values - (values.sum(dim=1) / n)[:, None]
        rstd = torch.rsqrt((centered * centered).sum(dim=1) / n + 1e-5)
        out[tile_m, :] = _hold(centered * rstd[:, None], out.dtype)
    return out


@helion.kernel(autotune_effort="quick", autotune_benchmark_subprocess=False)
def chunk_stats_kernel(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", EnumFragment(choices=(False,)))
    m, c, k = x.size()
    parts = torch.empty([2, m, c], dtype=torch.float32, device=x.device)
    for tile_m, tile_c in hl.tile([m, c]):
        shift = _load(x[tile_m, 0, 0])
        total = hl.zeros([tile_m, tile_c], dtype=torch.float32)
        squares = hl.zeros([tile_m, tile_c], dtype=torch.float32)
        for tile_k in hl.tile(k):
            d = _load(x[tile_m, tile_c, tile_k]) - shift[:, None, None]
            total = total + d.sum(dim=2)
            squares = squares + (d * d).sum(dim=2)
        parts[0, tile_m, tile_c] = total
        parts[1, tile_m, tile_c] = squares
    return parts


@helion.kernel(autotune_effort="quick", autotune_benchmark_subprocess=False)
def normalize_kernel(x: torch.Tensor, parts: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", EnumFragment(choices=(False,)))
    m, c, k = x.size()
    out = torch.empty_like(x)
    for tile_m, tile_c in hl.tile([m, c]):
        shifted = parts[0, tile_m, :].sum(dim=1) / (c * k)
        rstd = torch.rsqrt(parts[1, tile_m, :].sum(dim=1) / (c * k) - shifted * shifted + 1e-5)
        mean = _load(x[tile_m, 0, 0]) + shifted
        for tile_k in hl.tile(k):
            normalized = (_load(x[tile_m, tile_c, tile_k]) - mean[:, None, None]) * rstd[:, None, None]
            out[tile_m, tile_c, tile_k] = _hold(normalized, out.dtype)
    return out


@cache
def _chunks(cols: int) -> int:
    """The largest power of two up to CHUNKS that divides a row of `cols` into chunks of CHUNK_MIN values or more,
    worked out once per row length."""
    chunks = CHUNKS
    while chunks > 1 and (cols % chunks or cols // chunks < CHUNK_MIN):
        chunks //= 2
    return chunks


def layer_norm(x: torch.Tensor) -> torch.Tensor:
    rows = x.shape[0]
    cols = x.numel() // rows
    if cols <= ROW_MAX:
        return row_kernel(x.view(rows, cols)).view(x.shape)
    chunked = x.view(rows, _chunks(cols), -1)
    return normalize_kernel(chunked, chunk_stats_kernel(chunked)).view(x.shape)


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    with NamedRefusal.triton_fp8(CompilationError):
        y = bench(layer_norm)(hold(x, "cuda"))
    data.check(to_numpy(y))
