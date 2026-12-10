"""Correctness folder G2 in Triton: two kernels, the affine map 2x + 1 and its square, each the elementwise kernel of
the vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0), recorded once in a torch.cuda.CUDAGraph
and replayed, as triton.testing.do_bench_cudagraph records Triton launches (Triton has no graph API of its own). The
replay is timed and checked bit for bit against a direct launch of the same two kernels, then against the reference of
common.py; a consumer stream that waits on an event the producer stream recorded then copies what the producer wrote,
checked bit for bit too. The output is cleared before the timed replays, so a replay that recomputes nothing cannot
pass. A half input is read in its own type and the chain runs in float32, as krn's version does."""

import numpy as np
import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

BLOCK = 1024


@triton.jit
def affine_kernel(y_ptr, x_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    tl.store(y_ptr + offsets, 2.0 * tl.load(x_ptr + offsets, mask=mask).to(tl.float32) + 1.0, mask=mask)


@triton.jit
def square_kernel(z_ptr, y_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(z_ptr + offsets, y * y, mask=mask)


def chain(x: torch.Tensor) -> torch.Tensor:
    n = x.numel()
    y, z = (torch.empty_like(x, dtype=torch.float32) for _ in range(2))
    affine_kernel[(triton.cdiv(n, BLOCK),)](y, x, n, BLOCK=BLOCK)
    square_kernel[(triton.cdiv(n, BLOCK),)](z, y, n, BLOCK=BLOCK)
    return z


def replay(graph: torch.cuda.CUDAGraph, z: torch.Tensor) -> torch.Tensor:
    graph.replay()
    return z


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    source = hold(x, "cuda")
    direct = to_numpy(chain(source)).view(np.uint32)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        z = chain(source)
    z.zero_()
    replayed = to_numpy(bench(replay)(graph, z))
    np.testing.assert_array_equal(replayed.view(np.uint32), direct, err_msg="replay")
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    producer.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(producer):
        produced = chain(source)
    consumer.wait_event(producer.record_event())
    with torch.cuda.stream(consumer):
        copied = produced.clone()
    torch.cuda.current_stream().wait_stream(consumer)
    np.testing.assert_array_equal(to_numpy(copied).view(np.uint32), direct, err_msg="stream order")
    data.check(replayed.astype(np.float64))
