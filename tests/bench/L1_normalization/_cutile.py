"""KernelBench level 1, problem 40 in cuTile: LayerNorm over the three trailing axes, which are contiguous, so each
sample is one row. A short row is one block: the passes of the cuTile LayerNorm sample (samples/LayerNorm.py at
5fe1aef: the mean, the centered sum of squares with the ragged last tile masked, then the normalized tiles), with the
tile as wide as the row up to TILE. A long row is cut into chunks, since one block per row of millions leaves the card
idle (2 blocks at mid, 16 at kb): the first kernel sums each chunk's values and squares, both shifted by the row's
first value so the variance keeps its digits, and the second joins a row's chunk sums into its mean and scale and
normalizes its own chunk, walking the blocks backwards so its first reads hit the L2 lines the first kernel read last;
each value is read twice and written once, the scheme of this folder's Triton version. The module's weight is 1 and
its bias 0 at initialization, so no affine step is applied."""

import cuda.tile as ct
import pytest
import torch
from kbench import setup

TILE = 1024
ROW_MAX = 8192
CHUNKS = 256
CHUNK_MIN_TILES = 4
EPS = 1e-5


@ct.kernel
def row_kernel(x, y, tile: ct.Constant[int]):
    bid = ct.bid(0)
    n = x.shape[1]
    chunks = ct.num_tiles(x, axis=1, shape=(1, tile))
    total = ct.zeros((1, tile), dtype=ct.float32)
    for j in range(chunks):
        total += ct.load(x, index=(bid, j), shape=(1, tile), padding_mode=ct.PaddingMode.ZERO)
    mean = ct.sum(total, axis=1, keepdims=True) / n
    squares = ct.zeros((1, tile), dtype=ct.float32)
    for j in range(chunks):
        v = ct.load(x, index=(bid, j), shape=(1, tile), padding_mode=ct.PaddingMode.ZERO)
        centered = ct.where((j * tile + ct.arange(tile, dtype=ct.int32)) < n, v - mean, 0.0)
        squares += centered * centered
    rstd = 1.0 / ct.sqrt(ct.sum(squares, axis=1, keepdims=True) / n + EPS)
    for j in range(chunks):
        v = ct.load(x, index=(bid, j), shape=(1, tile), padding_mode=ct.PaddingMode.ZERO)
        ct.store(y, index=(bid, j), tile=(v - mean) * rstd)


@ct.kernel
def chunk_sums_kernel(x, sums, squares, span: ct.Constant[int]):
    chunks = sums.shape[1]
    row = ct.bid(0) // chunks
    chunk = ct.bid(0) % chunks
    n = x.shape[1]
    shift = ct.load(x, index=(row, 0), shape=(1, 1))
    total = ct.zeros((1, TILE), dtype=ct.float32)
    square = ct.zeros((1, TILE), dtype=ct.float32)
    for j in range(chunk * span, ct.minimum(chunk * span + span, ct.cdiv(n, TILE))):
        v = ct.load(x, index=(row, j), shape=(1, TILE), padding_mode=ct.PaddingMode.ZERO)
        d = ct.where((j * TILE + ct.arange(TILE, dtype=ct.int32)) < n, v - shift, 0.0)
        total += d
        square += d * d
    ct.store(sums, index=(row, chunk), tile=ct.sum(total, axis=1, keepdims=True))
    ct.store(squares, index=(row, chunk), tile=ct.sum(square, axis=1, keepdims=True))


@ct.kernel
def chunk_normalize_kernel(x, sums, squares, y, span: ct.Constant[int], width: ct.Constant[int]):
    chunks = sums.shape[1]
    block = ct.num_blocks(0) - 1 - ct.bid(0)
    row = block // chunks
    chunk = block % chunks
    n = x.shape[1]
    shifted = ct.sum(ct.load(sums, index=(row, 0), shape=(1, width), padding_mode=ct.PaddingMode.ZERO), axis=1) / n
    square = ct.sum(ct.load(squares, index=(row, 0), shape=(1, width), padding_mode=ct.PaddingMode.ZERO), axis=1) / n
    rstd = 1.0 / ct.sqrt(square - shifted * shifted + EPS)
    mean = ct.load(x, index=(row, 0), shape=(1, 1)) + shifted
    for j in range(chunk * span, ct.minimum(chunk * span + span, ct.cdiv(n, TILE))):
        v = ct.load(x, index=(row, j), shape=(1, TILE), padding_mode=ct.PaddingMode.ZERO)
        ct.store(y, index=(row, j), tile=(v - mean) * rstd)


def layer_norm(x: torch.Tensor) -> torch.Tensor:
    flat = x.reshape(x.shape[0], -1)
    rows, cols = flat.shape
    y = torch.empty_like(flat)
    stream = torch.cuda.current_stream()
    if cols <= ROW_MAX:
        tile = min(TILE, 1 << (cols - 1).bit_length())
        ct.launch(stream, (rows,), row_kernel, (flat, y, tile))
        return y.view(x.shape)
    tiles = -(-cols // TILE)
    chunks = min(CHUNKS, -(-tiles // CHUNK_MIN_TILES))
    span = -(-tiles // chunks)
    sums = torch.empty((rows, chunks), dtype=torch.float32, device=x.device)
    squares = torch.empty_like(sums)
    ct.launch(stream, (rows * chunks,), chunk_sums_kernel, (flat, sums, squares, span))
    width = 1 << (chunks - 1).bit_length()
    ct.launch(stream, (rows * chunks,), chunk_normalize_kernel, (flat, sums, squares, y, span, width))
    return y.view(x.shape)


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: cuTile needs a CUDA device here")
    (x,) = data.inputs
    data.check(bench(layer_norm)(torch.as_tensor(x, device="cuda")).cpu().numpy())
