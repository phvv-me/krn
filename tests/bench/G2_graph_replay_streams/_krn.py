"""Correctness folder G2 in krn: a recorded graph of two kernels replayed on the device, every replay checked bit for
bit against a direct launch of the same chain, and the launch checked against the reference of common.py. A consumer
stream that waits on a device event then reads what the producer wrote."""

import numpy as np
from kbench import setup

import krn
from krn import Vector, items, kernel
from krn import types as T
from tests.bench.common.py.block_operands import measure, place_inputs

REPLAYS = 5


@kernel
def affine[E: T.fp](x: Vector[E], y: Vector[T.f32]) -> None:
    for i in items(x):
        y[i] = 2.0 * x[i].to(T.f32) + 1.0


@kernel
def square(y: Vector[T.f32], z: Vector[T.f32]) -> None:
    for i in items(y):
        z[i] = y[i] * y[i]


@kernel
def assign(src: Vector[T.f32], dst: Vector[T.f32]) -> None:
    for i in items(src):
        dst[i] = src[i]


def chain(x, y, z) -> None:
    affine(x, y)
    square(y, z)


def bits(array: np.ndarray) -> np.ndarray:
    return array.view(np.uint32)


@setup
def check(data, bench, device):
    (source,), unpack = place_inputs(data, device)
    n = source.shape[0]
    y, z = (krn.empty(n, dtype=T.f32, device=device) for _ in range(2))
    for decode in unpack:
        decode()
    chain(source, y, z)
    direct = z.numpy().copy()
    graph = device.graph(chain, source, y, z)
    for replay in range(REPLAYS):
        assign(
            krn.zeros(n, dtype=T.f32, device=device), z
        )  # cleared first, so a replay that recomputes nothing cannot pass
        if replay == 0:
            measure(bench, unpack, graph, source, y, z)
        else:
            graph(source, y, z)
        np.testing.assert_array_equal(bits(z.numpy()), bits(direct), err_msg=f"{device} replay {replay}")
    producer, consumer = device.stream(), device.stream()
    with producer:
        chain(source, y, z)
    consumer.wait(producer.record())
    copied = krn.empty(n, dtype=T.f32, device=device)
    with consumer:
        assign(z, copied)
    np.testing.assert_array_equal(bits(copied.numpy()), bits(direct), err_msg=f"{device} stream order")
    data.check(direct)
