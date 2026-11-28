"""KernelBench level 1, the reductions over dimension 1 in Triton, one kernel an operation.

The row reduction of the Triton fused-softmax tutorial (python/tutorials/02-fused-softmax.py, revision v3.9.0) with
the reduced axis moved to dimension 1: a program reads a 256-column tile of one batch plane, walks dim1 a tile of
rows at a time into a running tile (a float32 sum, or the extreme padded with its identity, with the row index
beside it for an argument), and reduces it once; int64 batch offsets."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

BLOCK_R = 32


BLOCK_C = 256


@triton.jit
def mean_dim1_kernel(y_ptr, x_ptr, dim1, dim2, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    batch = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    rows = tl.arange(0, BLOCK_R)
    plane = x_ptr + batch * dim1 * dim2
    acc = tl.zeros([BLOCK_R, BLOCK_C], dtype=tl.float32)
    for start in range(0, dim1, BLOCK_R):
        idx = start + rows
        acc += tl.load(
            plane + idx[:, None] * dim2 + cols[None, :], mask=(idx[:, None] < dim1) & (cols[None, :] < dim2), other=0.0
        )
    tl.store(y_ptr + batch * dim2 + cols, tl.sum(acc, 0) / dim1, mask=cols < dim2)


def mean_over_dim1(x: torch.Tensor) -> torch.Tensor:
    batch, dim1, dim2 = x.shape
    y = x.new_empty(batch, dim2)
    mean_dim1_kernel[(batch, triton.cdiv(dim2, BLOCK_C))](
        y, x, dim1, dim2, BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C, num_warps=2
    )
    return y


@triton.jit
def max_dim1_kernel(y_ptr, x_ptr, dim1, dim2, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    batch = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    rows = tl.arange(0, BLOCK_R)
    plane = x_ptr + batch * dim1 * dim2
    acc = tl.full([BLOCK_R, BLOCK_C], float("-inf"), dtype=x_ptr.dtype.element_ty)
    for start in range(0, dim1, BLOCK_R):
        idx = start + rows
        tile = tl.load(
            plane + idx[:, None] * dim2 + cols[None, :],
            mask=(idx[:, None] < dim1) & (cols[None, :] < dim2),
            other=float("-inf"),
        )
        acc = tl.maximum(acc, tile)
    tl.store(y_ptr + batch * dim2 + cols, tl.max(acc, 0), mask=cols < dim2)


def max_dim1(x: torch.Tensor) -> torch.Tensor:
    batch, dim1, dim2 = x.shape
    y = x.new_empty(batch, dim2)
    max_dim1_kernel[(batch, triton.cdiv(dim2, BLOCK_C))](
        y, x, dim1, dim2, BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C, num_warps=2
    )
    return y


BLOCK_R_16 = 16


@triton.jit
def argmax_dim1_kernel(y_ptr, x_ptr, dim1, dim2, BLOCK_R_16: tl.constexpr, BLOCK_C: tl.constexpr):
    batch = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    rows = tl.arange(0, BLOCK_R_16)
    plane = x_ptr + batch * dim1 * dim2
    best = tl.full([BLOCK_C], float("-inf"), dtype=x_ptr.dtype.element_ty)
    at = tl.zeros([BLOCK_C], dtype=tl.int64)
    for start in range(0, dim1, BLOCK_R_16):
        idx = start + rows
        tile = tl.load(
            plane + idx[:, None] * dim2 + cols[None, :],
            mask=(idx[:, None] < dim1) & (cols[None, :] < dim2),
            other=float("-inf"),
        )
        tile_best, tile_at = tl.max(tile, 0, return_indices=True, return_indices_tie_break_left=True)
        take = tile_best > best
        best = tl.where(take, tile_best, best)
        at = tl.where(take, start + tile_at.to(tl.int64), at)
    tl.store(y_ptr + batch * dim2 + cols, at, mask=cols < dim2)


def argmax_dim1(x: torch.Tensor) -> torch.Tensor:
    batch, dim1, dim2 = x.shape
    y = x.new_empty(batch, dim2, dtype=torch.int64)
    argmax_dim1_kernel[(batch, triton.cdiv(dim2, BLOCK_C))](
        y, x, dim1, dim2, BLOCK_R_16=BLOCK_R_16, BLOCK_C=BLOCK_C, num_warps=2
    )
    return y


@triton.jit
def argmin_dim1_kernel(y_ptr, x_ptr, dim1, dim2, BLOCK_R_16: tl.constexpr, BLOCK_C: tl.constexpr):
    batch = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    rows = tl.arange(0, BLOCK_R_16)
    plane = x_ptr + batch * dim1 * dim2
    best = tl.full([BLOCK_C], float("inf"), dtype=x_ptr.dtype.element_ty)
    at = tl.zeros([BLOCK_C], dtype=tl.int64)
    for start in range(0, dim1, BLOCK_R_16):
        idx = start + rows
        tile = tl.load(
            plane + idx[:, None] * dim2 + cols[None, :],
            mask=(idx[:, None] < dim1) & (cols[None, :] < dim2),
            other=float("inf"),
        )
        tile_best, tile_at = tl.min(tile, 0, return_indices=True, return_indices_tie_break_left=True)
        take = tile_best < best
        best = tl.where(take, tile_best, best)
        at = tl.where(take, start + tile_at.to(tl.int64), at)
    tl.store(y_ptr + batch * dim2 + cols, at, mask=cols < dim2)


def argmin_dim1(x: torch.Tensor) -> torch.Tensor:
    batch, dim1, dim2 = x.shape
    y = x.new_empty(batch, dim2, dtype=torch.int64)
    argmin_dim1_kernel[(batch, triton.cdiv(dim2, BLOCK_C))](
        y, x, dim1, dim2, BLOCK_R_16=BLOCK_R_16, BLOCK_C=BLOCK_C, num_warps=2
    )
    return y


@triton.jit
def min_dim1_kernel(y_ptr, x_ptr, dim1, dim2, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    batch = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    rows = tl.arange(0, BLOCK_R)
    plane = x_ptr + batch * dim1 * dim2
    acc = tl.full([BLOCK_R, BLOCK_C], float("inf"), dtype=x_ptr.dtype.element_ty)
    for start in range(0, dim1, BLOCK_R):
        idx = start + rows
        tile = tl.load(
            plane + idx[:, None] * dim2 + cols[None, :],
            mask=(idx[:, None] < dim1) & (cols[None, :] < dim2),
            other=float("inf"),
        )
        acc = tl.minimum(acc, tile)
    tl.store(y_ptr + batch * dim2 + cols, tl.min(acc, 0), mask=cols < dim2)


def min_dim1(x: torch.Tensor) -> torch.Tensor:
    batch, dim1, dim2 = x.shape
    y = x.new_empty(batch, dim2)
    min_dim1_kernel[(batch, triton.cdiv(dim2, BLOCK_C))](
        y, x, dim1, dim2, BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C, num_warps=2
    )
    return y


VERSIONS = {
    "L1_048_mean_reduction": mean_over_dim1,
    "L1_049_max_reduction_over_a_dimension": max_dim1,
    "L1_051_argmax_over_a_dimension": argmax_dim1,
    "L1_052_argmin_over_a_dimension": argmin_dim1,
    "L1_053_min_reduction_over_a_dimension": min_dim1,
}


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(VERSIONS[data.problem])(hold(x, "cuda"))))
