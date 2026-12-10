"""Correctness folder G2 in eager PyTorch: the chain (2x + 1)^2 recorded once in a torch.cuda.CUDAGraph and replayed,
the replay timed and checked bit for bit against a direct launch of the same chain, then against the reference of
common.py. A consumer stream that waits on an event the producer stream recorded then copies what the producer wrote,
checked bit for bit too. The graph and streams of torch.cuda (torch 2.15, docs/source/notes/cuda.rst, CUDA Graphs);
the output is cleared before the timed replays, so a replay that recomputes nothing cannot pass. A half input is read
in its own type and the chain runs in float32, as krn's version does."""

import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import hold, to_numpy


def chain(x: torch.Tensor) -> torch.Tensor:
    y = x.float() * 2.0 + 1.0
    return y * y


def replay(graph: torch.cuda.CUDAGraph, z: torch.Tensor) -> torch.Tensor:
    graph.replay()
    return z


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: torch.cuda.CUDAGraph needs a CUDA device here")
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
