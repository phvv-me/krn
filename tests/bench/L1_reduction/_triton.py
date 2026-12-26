"""The reductions in Triton.

Over dimension 1, the row reduction of the Triton fused-softmax tutorial (python/tutorials/02-fused-softmax.py, revision
v3.9.0) with the reduced axis moved there: a program reads a 256-column tile of one batch plane, walks dim1 a tile of
rows at a time into a running tile (a float32 sum, or the extreme padded with its identity, with the row index beside
it for an argument), and reduces it once; int64 batch offsets.

The sum of a whole vector takes two passes with a fixed order and no atomics: on the flat block grid of the vector-add
tutorial (python/tutorials/01-vector-add.py) each program sums its 4096-element block with one tl.sum into a buffer of
partials, and one program folds the partials 1024 at a time into a float32 tile and sums it once; int64 offsets."""

from functools import partial

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

BLOCK_C = 256
BLOCK = 4096
FOLD = 1024


@triton.jit
def _tile(x_ptr, batch, first, cols, dim1, dim2, fill, BLOCK_R: tl.constexpr):
    """The rows of a batch plane from `first` at `cols`, as float32, and `fill` past the plane's edges."""
    rows = (first + tl.arange(0, BLOCK_R))[:, None]
    ptrs = x_ptr + batch * dim1 * dim2 + rows * dim2 + cols[None, :]
    mask = (rows < dim1) & (cols[None, :] < dim2)
    return tl.where(mask, tl.load(ptrs, mask=mask, other=0.0).to(tl.float32), fill)


@triton.jit
def value_kernel(y_ptr, x_ptr, dim1, dim2, OP: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    batch = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    fill = float("-inf") if OP == "max" else float("inf") if OP == "min" else 0.0
    acc = tl.full([BLOCK_R, BLOCK_C], fill, dtype=tl.float32)
    for start in range(0, dim1, BLOCK_R):
        tile = _tile(x_ptr, batch, start, cols, dim1, dim2, fill, BLOCK_R)
        if OP == "max":
            acc = tl.maximum(acc, tile)
        elif OP == "min":
            acc = tl.minimum(acc, tile)
        else:
            acc += tile
    if OP == "max":
        y = tl.max(acc, 0)
    elif OP == "min":
        y = tl.min(acc, 0)
    elif OP == "mean":
        y = tl.sum(acc, 0) / dim1
    else:
        y = tl.sum(acc, 0)
    tl.store(y_ptr + batch * dim2 + cols, y.to(y_ptr.dtype.element_ty), mask=cols < dim2)


@triton.jit
def argument_kernel(y_ptr, x_ptr, dim1, dim2, SIGN: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    """The first index of the largest value times SIGN, 1 for argmax and -1 for argmin."""
    batch = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    best = tl.full([BLOCK_C], float("-inf"), dtype=tl.float32)
    at = tl.zeros([BLOCK_C], dtype=tl.int64)
    for start in range(0, dim1, BLOCK_R):
        tile = _tile(x_ptr, batch, start, cols, dim1, dim2, SIGN * float("-inf"), BLOCK_R) * SIGN
        tile_best, tile_at = tl.max(tile, 0, return_indices=True, return_indices_tie_break_left=True)
        take = tile_best > best
        best = tl.where(take, tile_best, best)
        at = tl.where(take, start + tile_at.to(tl.int64), at)
    tl.store(y_ptr + batch * dim2 + cols, at, mask=cols < dim2)


def value(x: torch.Tensor, op: str) -> torch.Tensor:
    batch, dim1, dim2 = x.shape
    y = x.new_empty(batch, dim2)
    grid = (batch, triton.cdiv(dim2, BLOCK_C))
    value_kernel[grid](y, x, dim1, dim2, OP=op, BLOCK_R=32, BLOCK_C=BLOCK_C, num_warps=2)
    return y


def argument(x: torch.Tensor, sign: int) -> torch.Tensor:
    batch, dim1, dim2 = x.shape
    y = x.new_empty(batch, dim2, dtype=torch.int64)
    grid = (batch, triton.cdiv(dim2, BLOCK_C))
    argument_kernel[grid](y, x, dim1, dim2, SIGN=sign, BLOCK_R=16, BLOCK_C=BLOCK_C, num_warps=2)
    return y


@triton.jit
def partial_sums_kernel(partial_ptr, x_ptr, n, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    offsets = block.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    tl.store(partial_ptr + block, tl.sum(tl.load(x_ptr + offsets, mask=offsets < n, other=0.0), 0))


@triton.jit
def total_kernel(y_ptr, partial_ptr, m, FOLD: tl.constexpr):
    acc = tl.zeros([FOLD], dtype=tl.float32)
    for start in range(0, m, FOLD):
        offsets = start + tl.arange(0, FOLD)
        acc += tl.load(partial_ptr + offsets, mask=offsets < m, other=0.0)
    tl.store(y_ptr, tl.sum(acc, 0))


def total(x: torch.Tensor) -> torch.Tensor:
    m = triton.cdiv(x.numel(), BLOCK)
    partials = x.new_empty(m)
    y = x.new_empty(1)
    partial_sums_kernel[(m,)](partials, x, x.numel(), BLOCK=BLOCK, num_warps=8)
    total_kernel[(1,)](y, partials, m, FOLD=FOLD, num_warps=4)
    return y


VERSIONS = {name: partial(value, op=name) for name in ("sum", "mean", "max", "min")} | {
    "argmax": partial(argument, sign=1),
    "argmin": partial(argument, sign=-1),
}


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    result = bench(total if data.params.get("whole") else VERSIONS[data.params["op"]])(hold(x, "cuda"))
    data.check(to_numpy(result.unsqueeze(1) if data.params.get("keepdims") else result))
