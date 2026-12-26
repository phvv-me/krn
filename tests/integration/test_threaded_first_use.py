import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import krn
from krn import Items, T, Vector, host, items, kernel
from krn.backends import Lowered

THREADS = 8


@kernel
def saxpy(a: T.f32, x: Vector[T.f32], y: Vector[T.f32]) -> None:
    for i in items(x):
        y[i] = a * x[i] + y[i]


def _first_launches(device: host.Device, n: int) -> list[tuple[Lowered, np.ndarray]]:
    """`THREADS` threads make the first launch of `saxpy` on `device` at once, each on its own pair of tensors."""
    x = np.arange(n, dtype=np.float32)
    launcher = device.launcher(saxpy, Items(n))
    barrier = threading.Barrier(THREADS)

    def first_launch(index: int) -> tuple[Lowered, np.ndarray]:
        dx = krn.tensor(x, device=device)
        dy = krn.tensor(np.full(n, index, dtype=np.float32), device=device)
        barrier.wait()
        _, lowered = launcher.plan(launcher.arguments(T.f32(2.5), dx, dy))
        launcher(T.f32(2.5), dx, dy)
        return lowered, dy.numpy()

    with ThreadPoolExecutor(max_workers=THREADS) as pool:
        return list(pool.map(first_launch, range(THREADS)))


@pytest.mark.hardware
def test_first_launch_from_many_threads_compiles_once_and_agrees_with_numpy() -> None:
    for device in krn.devices():
        n = 64
        results = _first_launches(device, n)
        lowered = [plan for plan, _ in results]
        assert all(plan is lowered[0] for plan in lowered), f"{device.token} compiled the kernel more than once"
        x = np.arange(n, dtype=np.float32)
        for index, (_, got) in enumerate(results):
            np.testing.assert_allclose(got, np.float32(2.5) * x + index, rtol=1e-5, atol=1e-6)
