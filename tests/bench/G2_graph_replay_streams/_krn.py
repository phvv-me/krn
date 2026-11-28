"""Correctness folder G2 in krn: a recorded graph of two kernels replayed on the device, every replay checked bit for
bit against a direct launch of the same chain, and the launch checked against the reference of common.py. A consumer
stream that waits on a device event then reads what the producer wrote. The CPU backend records no graph yet and
refuses by name: that item is skipped as unsupported, a distinct state, and any other refusal fails."""

import numpy as np
import pytest
from kbench import setup

import krn
from krn import Vector, items, kernel
from krn import types as T
from krn.errors import TargetError
from krn.facts.targets import CPU

REPLAYS = 5


@kernel
def affine(x: Vector[T.f32], y: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        y[i] = 2.0 * x[i] + 1.0


@kernel
def square(y: Vector[T.f32], z: Vector[T.f32]) -> None:
    for i in items(y.shape[0]):
        z[i] = y[i] * y[i]


@kernel
def assign(src: Vector[T.f32], dst: Vector[T.f32]) -> None:
    for i in items(src.shape[0]):
        dst[i] = src[i]


def chain(x, y, z) -> None:
    affine(x, y)
    square(y, z)


def bits(array: np.ndarray) -> np.ndarray:
    return array.view(np.uint32)


@setup
def check(data, bench, device):
    (x,) = data.inputs
    n = x.shape[0]
    source, y, z = (
        krn.tensor(x, device=device),
        krn.empty(n, dtype=T.f32, device=device),
        krn.empty(n, dtype=T.f32, device=device),
    )
    if isinstance(device.target, CPU):
        with pytest.raises(TargetError, match="records no graph yet"):
            device.graph(chain, source, y, z)
        pytest.skip("unsupported on the CPU: no graph is recorded there yet, so the replay item does not run")
    chain(source, y, z)
    direct = z.numpy().copy()
    graph = device.graph(chain, source, y, z)
    for replay in range(REPLAYS):
        assign(
            krn.zeros(n, dtype=T.f32, device=device), z
        )  # cleared first, so a replay that recomputes nothing cannot pass
        (bench(graph) if replay == 0 else graph)(source, y, z)  # the first replay is the timed call
        np.testing.assert_array_equal(bits(z.numpy()), bits(direct), err_msg=f"{device} replay {replay}")
    producer, consumer = device.stream(), device.stream()
    with producer:
        chain(source, y, z)
    consumer.wait(producer.record())
    copied = krn.empty(n, dtype=T.f32, device=device)
    with consumer:
        assign(z, copied)
    np.testing.assert_array_equal(bits(copied.numpy()), bits(direct), err_msg=f"{device} stream order")
    data.check(direct.astype(np.float64))
