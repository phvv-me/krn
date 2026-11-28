"""KernelBench level 1, problem 12 in Triton: C = diag(A) @ B, row i of B scaled by A[i].

The flat elementwise kernel of the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0),
1024 lanes per program over the flattened output with int64 offsets and a mask; each lane reads its row's scale from A,
which stays in cache across the row, at offset // COLS, the row length a compile-time constant (one kernel per
shape), so the int64 division becomes a multiply and shift. float32 throughout, one rounding per entry."""

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

BLOCK = 1024


@triton.jit
def diag_matmul_kernel(c_ptr, a_ptr, b_ptr, n_elements, COLS: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    scale = tl.load(a_ptr + offsets // COLS, mask=mask)
    b = tl.load(b_ptr + offsets, mask=mask)
    tl.store(c_ptr + offsets, scale * b, mask=mask)


def diag_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    n = b.numel()
    c = torch.empty_like(b)
    diag_matmul_kernel[(triton.cdiv(n, BLOCK),)](c, a, b, n, COLS=b.shape[1], BLOCK=BLOCK)
    return c


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    a, b = (hold(t, "cuda") for t in data.inputs)
    data.check(to_numpy(bench(diag_matmul)(a, b)))
