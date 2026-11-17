"""Graph replay on every device `krn.devices()` lists: a graph records its launches once and replays them on the
tensors it was recorded with, which read whatever those tensors hold at each replay, and a recording that needs the
host mid-graph is refused by name. The CPU backend records no graph yet, so on the CPU device the case asserts that
refusal by name instead of a replay."""

import numpy as np
import pytest

import krn
from krn import Vector, items, kernel
from krn import types as T
from krn.errors import TargetError
from krn.facts.targets import CPU, Apple

N = 1 << 21  # 8 MiB of float32 per tensor, so every replay makes buffers of a real size resident


@kernel
def assign(src: Vector[T.f32], dst: Vector[T.f32]) -> None:
    for i in items(src.shape[0]):
        dst[i] = src[i]


@kernel
def affine(x: Vector[T.f32], y: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        y[i] = 2.0 * x[i] + 1.0


@kernel
def square(y: Vector[T.f32], z: Vector[T.f32]) -> None:
    for i in items(y.shape[0]):
        z[i] = y[i] * y[i]


@kernel
def positive(x: Vector[T.f32], y: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        assert x[i] > 0.0
        y[i] = x[i]


def chain(x, y, z) -> None:
    affine(x, y)
    square(y, z)


def reads_back(x, y) -> None:
    affine(x, y)
    y.numpy()


def test_a_replay_of_a_multi_megabyte_graph_reads_each_tensor_as_it_holds_it_on_every_device() -> None:
    rng = np.random.default_rng(0)
    first, second = (rng.standard_normal(N).astype(np.float32) for _ in range(2))
    for device in krn.devices():
        x, y, z = (
            krn.tensor(first, device=device),
            krn.empty(N, dtype=T.f32, device=device),
            krn.empty(N, dtype=T.f32, device=device),
        )
        if isinstance(device.target, CPU):
            with pytest.raises(TargetError, match="records no graph yet"):
                device.graph(chain, x, y, z)
            continue
        graph = device.graph(chain, x, y, z)
        graph(x, y, z)
        np.testing.assert_allclose(z.numpy(), (2 * first + 1) ** 2, rtol=1e-5)
        assign(krn.tensor(second, device=device), x)  # the recorded input now holds new contents
        graph(x, y, z)
        np.testing.assert_allclose(z.numpy(), (2 * second + 1) ** 2, rtol=1e-5)
        with pytest.raises(TargetError, match="rebinding the arguments"):
            graph(krn.tensor(first, device=device), y, z)


def test_a_graph_refuses_a_kernel_with_an_error_buffer_by_name_on_every_device() -> None:
    x = np.ones(64, dtype=np.float32)
    for device in krn.devices():
        if isinstance(device.target, CPU):
            with pytest.raises(TargetError, match="records no graph yet"):
                device.graph(positive, krn.tensor(x, device=device), krn.empty(64, dtype=T.f32, device=device))
            continue
        with pytest.raises(TargetError, match="graph capture of positive"):
            device.graph(positive, krn.tensor(x, device=device), krn.empty(64, dtype=T.f32, device=device))


def test_a_graph_refuses_a_read_back_to_the_host_while_it_records_on_apple() -> None:
    """A CUDA capture reaches the driver's read instead, a fault of its own, so only the Apple refusal is named here."""
    x = np.ones(64, dtype=np.float32)
    for device in krn.devices():
        if isinstance(device.target, Apple):
            with pytest.raises(TargetError, match="a sync in a graph capture"):
                device.graph(reads_back, krn.tensor(x, device=device), krn.empty(64, dtype=T.f32, device=device))
