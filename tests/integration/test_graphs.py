import numpy as np
import pytest

import krn
from krn import Vector, items, kernel, la
from krn import types as T
from krn.errors import TargetError
from krn.facts.targets import CPU, NV, Apple

N = 1 << 21


@kernel
def assign(src: Vector[T.f32], dst: Vector[T.f32]) -> None:
    for i in items(src):
        dst[i] = src[i]


@kernel
def affine(x: Vector[T.f32], y: Vector[T.f32]) -> None:
    for i in items(x):
        y[i] = 2.0 * x[i] + 1.0


@kernel
def square(y: Vector[T.f32], z: Vector[T.f32]) -> None:
    for i in items(y):
        z[i] = y[i] * y[i]


@kernel
def positive(x: Vector[T.f32], y: Vector[T.f32]) -> None:
    for i in items(x):
        assert x[i] > 0.0
        y[i] = x[i]


@kernel
def scaled(x: Vector[T.f32], scale: T.f32) -> Vector[T.f32]:
    y = krn.empty_like(x)
    for i in items(x):
        y[i] = x[i] * scale
    return y


def test_cpu_capture_retains_intermediate_storage_and_only_runs_launches_on_replay() -> None:
    device = next((place for place in krn.devices() if isinstance(place.target, CPU)), None)
    if device is None:
        pytest.skip("requires a host CPU")
    host = np.arange(38, dtype=np.float32)[::2]
    x = krn.tensor(host, device=device)
    y = krn.tensor(np.zeros_like(host), device=device)
    empty = krn.empty(0, dtype=T.f32, device=device)
    scale = T.f32(-1.125)
    captures = []

    def pipeline() -> None:
        captures.append(x.device.launch_stream().capturing)
        scaled(empty, scale)
        assign(scaled(x, scale), y)

    graph = device.graph(pipeline)
    np.testing.assert_array_equal(y.numpy(), np.zeros_like(host))
    for offset in (0, 11):
        assign(krn.tensor(host + offset, device=device), x)
        graph.submit().wait()
        np.testing.assert_array_equal(y.numpy(), (host + offset) * -1.125)
    assert captures == [True]


def chain(x, y, z) -> None:
    affine(x, y)
    square(y, z)


def softmax_into(rows: krn.Tensor, outputs: list[krn.Tensor]) -> None:
    outputs.append(la.softmax(rows))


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
        graph = device.graph(chain, x, y, z)
        graph(x, y, z)
        np.testing.assert_allclose(z.numpy(), (2 * first + 1) ** 2, rtol=1e-5)
        assign(krn.tensor(second, device=device), x)
        graph(x, y, z)
        np.testing.assert_allclose(z.numpy(), (2 * second + 1) ** 2, rtol=1e-5)
        with pytest.raises(TargetError, match="rebinding the arguments"):
            graph(krn.tensor(first, device=device), y, z)


def test_a_cuda_graph_of_a_call_that_allocates_its_output_replays_it_as_the_held_call_computes_it() -> None:
    rng = np.random.default_rng(3)
    for device in krn.devices():
        if not isinstance(device.target, NV):
            continue
        host = rng.uniform(-1, 1, (4, 8)).astype(np.float32)
        rows, outputs = krn.tensor(host, device=device), []
        graph = device.graph(softmax_into, rows, outputs)
        for scale in (1, 2, 3):
            assign(krn.tensor((host * scale).ravel(), device=device), rows.reshape(32))
            graph(rows, outputs)
            np.testing.assert_array_equal(outputs[0].numpy(), la.softmax(rows).numpy(), err_msg=str(device))


def test_graphs_with_kernel_error_buffers() -> None:
    x = np.ones(64, dtype=np.float32)
    for device in krn.devices():
        if isinstance(device.target, CPU):
            source = krn.tensor(x, device=device)
            out = krn.empty(64, dtype=T.f32, device=device)
            graph = device.graph(positive, source, out)
            graph.submit(source, out).wait()
            assign(krn.tensor(np.where(np.arange(64) == 13, -1, 1).astype(np.float32), device=device), source)
            event = graph.submit(source, out)
            assign(krn.tensor(x, device=device), source)
            graph(source, out)
            with pytest.raises(AssertionError):
                event.wait()
            np.testing.assert_array_equal(out.numpy(), x)
            continue
        with pytest.raises(TargetError, match="graph capture of positive"):
            device.graph(positive, krn.tensor(x, device=device), krn.empty(64, dtype=T.f32, device=device))


def test_a_graph_refuses_a_read_back_to_the_host_while_it_records_on_cpu_or_apple() -> None:
    x = np.ones(64, dtype=np.float32)
    for device in krn.devices():
        if isinstance(device.target, (CPU, Apple)):
            with pytest.raises(TargetError, match="a sync in a graph capture"):
                device.graph(reads_back, krn.tensor(x, device=device), krn.empty(64, dtype=T.f32, device=device))
