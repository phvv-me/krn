"""A graph captured on one thread while another thread launches on its own stream, on every device `krn.devices()`
lists. The replay of the graph and the other thread's launch each match NumPy, and on CUDA the buffers the capture
allocates come from the graph's own memory resource, while the tensor the other thread allocates does not. The two
threads run at the same time but are not forced to overlap at the device, so the claim is that neither sees the other's
results. The CPU backend records no graph and refuses by name, as `test_graphs.py` asserts."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import krn
from krn import Items, Vector, items, kernel
from krn import types as T
from krn._devices.allocation import Provider
from krn.errors import TargetError
from krn.facts.targets import CPU
from krn.runtime.host import Device, Graph

N = 1 << 20  # 4 MiB of float32 per tensor


@kernel
def affine(x: Vector[T.f32], y: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        y[i] = 2.0 * x[i] + 1.0


@kernel
def square(y: Vector[T.f32], z: Vector[T.f32]) -> None:
    for i in items(y.shape[0]):
        z[i] = y[i] * y[i]


def _capture(device: Device, x, z) -> tuple[Graph, list[krn.Tensor]]:
    """The graph of a chain whose middle tensor is allocated while the graph records, and that tensor."""
    held: list[krn.Tensor] = []

    def chain(x, z) -> None:
        y = krn.empty(N, dtype=T.f32, device=device)
        held.append(y)
        affine(x, y)
        square(y, z)

    return device.graph(chain, x, z), held


def _launch_on_own_stream(device: Device, launch, source, destination) -> None:
    stream = device.stream()
    with stream:
        launch(source, destination)
    stream.record().wait()


def test_graph_capture_on_one_thread_and_a_launch_on_another_each_match_numpy_on_every_device() -> None:
    rng = np.random.default_rng(7)
    host_x, host_other = (rng.standard_normal(N).astype(np.float32) for _ in range(2))
    for device in krn.devices():
        x, z = krn.tensor(host_x, device=device), krn.empty(N, dtype=T.f32, device=device)
        if isinstance(device.target, CPU):
            with pytest.raises(TargetError, match="records no graph yet"):
                _capture(device, x, z)
            continue
        other_in, other_out = krn.tensor(host_other, device=device), krn.empty(N, dtype=T.f32, device=device)
        launch = device.launcher(affine, Items(N))
        with ThreadPoolExecutor(max_workers=2) as pool:
            capturing = pool.submit(_capture, device, x, z)
            launching = pool.submit(_launch_on_own_stream, device, launch, other_in, other_out)
            graph, held = capturing.result(timeout=120)  # a failure in either thread is raised here, never lost
            launching.result(timeout=120)
        np.testing.assert_allclose(other_out.numpy(), 2.0 * host_other + 1.0, rtol=1e-5, err_msg=str(device))
        assert other_out.allocation.provider is not Provider.GRAPH, device
        graph(x, z)
        np.testing.assert_allclose(z.numpy(), (2.0 * host_x + 1.0) ** 2, rtol=1e-5, err_msg=str(device))
        if str(device.target.arch).startswith("sm_"):  # CUDA: the captured buffers come from the graph's resource
            assert held[0].allocation.provider is Provider.GRAPH, device
