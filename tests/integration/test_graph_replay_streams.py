"""Graph replays and ordered streams on every device `krn.devices()` lists, against a float64 reference and bit for bit.

A replay of an unchanged graph returns the bits of the first direct launch, on every replay, and after the recorded
input changes each replay returns the bits of a direct launch on the new contents. A device event orders a second stream
after the first, so the second stream reads exactly what the first wrote, and a graph replayed on a stream after an
event of another stream reads the same. A device without graph support refuses by name (the CPU backend records no
graph yet): the case asserts that refusal, and the graph-free stream case still runs there.
"""

import numpy as np
import pytest

import krn
from krn import Vector, host, items, kernel
from krn import types as T
from krn.errors import TargetError
from krn.facts.targets import CPU

N = 1 << 16  # 256 KiB of float32 per tensor
REPLAYS = 5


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


def chain(x, y, z) -> None:
    affine(x, y)
    square(y, z)


def _bits(array: np.ndarray) -> np.ndarray:
    return array.view(np.uint32)


def _reference(source: np.ndarray) -> np.ndarray:
    """The float64 square of the affine map of `source`, cast to float32 once for the comparison."""
    return ((2.0 * source.astype(np.float64) + 1.0) ** 2).astype(np.float32)


def _replays(device: host.Device, graph: host.Graph, x: krn.Tensor, y: krn.Tensor, z: krn.Tensor) -> list[np.ndarray]:
    """Each replay, with z zeroed first so that a replay which recomputes nothing cannot pass."""
    copies = []
    for _ in range(REPLAYS):
        assign(krn.zeros(N, dtype=T.f32, device=device), z)
        graph(x, y, z)
        copies.append(z.numpy().copy())
    return copies


def test_each_replay_is_bitwise_the_first_launch_and_the_reference_on_every_device() -> None:
    rng = np.random.default_rng(1)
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
        chain(x, y, z)
        launched = z.numpy().copy()
        np.testing.assert_allclose(launched, _reference(first), rtol=1e-6)
        graph = device.graph(chain, x, y, z)
        for replay, copy in enumerate(_replays(device, graph, x, y, z)):
            np.testing.assert_array_equal(_bits(copy), _bits(launched), err_msg=f"{device} replay {replay}")
        assign(krn.tensor(second, device=device), x)
        replays = _replays(device, graph, x, y, z)
        chain(x, y, z)
        relaunched = z.numpy().copy()
        np.testing.assert_allclose(relaunched, _reference(second), rtol=1e-6)
        for replay, copy in enumerate(replays):
            np.testing.assert_array_equal(_bits(copy), _bits(relaunched), err_msg=f"{device} changed {replay}")


def test_a_device_event_orders_a_second_stream_after_the_first_and_the_result_is_exact_on_every_device() -> None:
    source = np.random.default_rng(2).standard_normal(N).astype(np.float32)
    for device in krn.devices():
        x, y, z, w = (krn.tensor(source, device=device), *(krn.empty(N, dtype=T.f32, device=device) for _ in range(3)))
        producer, consumer = device.stream(), device.stream()
        with producer:
            affine(x, y)
            square(y, z)
        consumer.wait(producer.record())
        with consumer:
            assign(z, w)
        affine_ref = 2 * source + 1
        np.testing.assert_array_equal(w.numpy(), affine_ref * affine_ref, err_msg=str(device))


def test_a_graph_replayed_on_a_stream_after_an_event_of_another_stream_reads_the_new_contents_on_every_device() -> None:
    rng = np.random.default_rng(3)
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
        writer, replayer = device.stream(), device.stream()
        with writer:
            assign(krn.tensor(second, device=device), x)
        replayer.wait(writer.record())
        with replayer:
            replay = graph.submit(x, y, z)
        replay.wait()
        replayed = z.numpy().copy()
        chain(x, y, z)
        np.testing.assert_array_equal(_bits(replayed), _bits(z.numpy()), err_msg=str(device))
        np.testing.assert_allclose(replayed, _reference(second), rtol=1e-6)
