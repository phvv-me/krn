"""KernelBench level 1, problem 26 in CuTe DSL: the exact GELU, x * Phi(x) with erf, on the flat float32 tensor. The
elementwise_add example of the CuTe DSL (examples/python/CuTeDSL/cute/ampere/kernel/elementwise/elementwise_add.py at
b2f249acd): a tiled copy whose atom moves 128 bits, so each thread loads and stores four contiguous values in one
instruction, predicated on an identity tensor at the ragged end; cute.math.erf at full precision. A length that is not a
multiple of four takes the 32-bit atom. Each width is compiled once with TVM-FFI, so a call passes torch tensors
straight to the launch on torch's current stream."""

from functools import cache

import cutlass
import cutlass.cute as cute
import pytest
import torch
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from kbench import setup

THREADS = 256


@cute.kernel
def gelu_kernel(gx: cute.Tensor, gy: cute.Tensor, cy: cute.Tensor, shape: cute.Shape, tiled: cute.TiledCopy):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    thread = tiled.get_slice(tid)
    src = thread.partition_S(gx[None, bid])
    dst = thread.partition_D(gy[None, bid])
    coords = thread.partition_S(cy[None, bid])
    if cute.elem_less(coords[0], shape):
        values = cute.make_fragment_like(src)
        cute.copy(tiled, src, values)
        v = values.load()
        values.store(0.5 * v * (1.0 + cute.math.erf(v * 0.7071067811865476)))
        cute.copy(tiled, values, dst)


@cute.jit
def launch_gelu(x: cute.Tensor, y: cute.Tensor, stream, copy_bits: cutlass.Constexpr):
    width = copy_bits // x.element_type.width
    atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), x.element_type, num_bits_per_copy=copy_bits)
    tiled = cute.make_tiled_copy_tv(atom, cute.make_layout(THREADS), cute.make_layout(width))
    tile = (THREADS * width,)
    gx = cute.zipped_divide(x, tile)
    gelu_kernel(
        gx, cute.zipped_divide(y, tile), cute.zipped_divide(cute.make_identity_tensor(x.shape), tile), x.shape, tiled
    ).launch(grid=(cute.size(gx, mode=[1]), 1, 1), block=(THREADS, 1, 1), stream=stream)


@cache
def compiled(copy_bits: int):
    width = copy_bits // 32
    n = cute.sym_int64(divisibility=width)
    flat = make_fake_compact_tensor(cutlass.Float32, (n,), assumed_align=copy_bits // 8)
    return cute.compile(
        launch_gelu, flat, flat, make_fake_stream(use_tvm_ffi_env_stream=True), copy_bits, options="--enable-tvm-ffi"
    )


def erf_gelu(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty_like(x)
    compiled(128 if x.numel() % 4 == 0 else 32)(x.view(-1), y.view(-1))
    return y


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: CuTe DSL needs a CUDA device here")
    (x,) = data.inputs
    data.check(bench(erf_gelu)(torch.as_tensor(x, device="cuda")).cpu().numpy())
