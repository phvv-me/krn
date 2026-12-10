"""Correctness folder G2 in Helion: two kernels, the affine map 2x + 1 and its square, each the 1-D tile loop of
examples/add.py (revision v1.6.0), recorded once in a torch.cuda.CUDAGraph after a direct call has compiled them, and
replayed (Helion has no graph API of its own; its launches go on torch's current stream). The replay is timed and
checked bit for bit against a direct launch of the same two kernels, then against the reference of common.py; a
consumer stream that waits on an event the producer stream recorded then copies what the producer wrote, checked bit
for bit too. The output is cleared before the timed replays, so a replay that recomputes nothing cannot pass. Fixed
Configs, FMA contraction off, no autotuning. A half input is read in its own type and the chain runs in float32, as
krn's version does."""

import helion
import helion.language as hl
import numpy as np
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[1024], num_warps=4, _triton_config_enable_fp_fusion=False))
def affine(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    y = torch.empty_like(x, dtype=torch.float32)
    for tile in hl.tile(x.size(0)):
        y[tile] = x[tile].to(torch.float32) * 2.0 + 1.0
    return y


@helion.kernel(config=helion.Config(block_sizes=[1024], num_warps=4, _triton_config_enable_fp_fusion=False))
def square(y: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    z = torch.empty_like(y)
    for tile in hl.tile(y.size(0)):
        z[tile] = y[tile] * y[tile]
    return z


def chain(x: torch.Tensor) -> torch.Tensor:
    return square(affine(x))


def replay(graph: torch.cuda.CUDAGraph, z: torch.Tensor) -> torch.Tensor:
    graph.replay()
    return z


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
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
