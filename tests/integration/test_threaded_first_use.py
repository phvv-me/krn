"""Shared state reached from several threads at once, on every device `krn.devices()` lists: the first launch of one
kernel from many threads compiles it once and every thread gets NumPy's answer, and a second profiler started while one
is active is refused by name."""

import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import krn
from krn import Items, T, host
from krn.backends.lowered import Lowered
from krn.profile import Profiler
from tests.helpers.example_kernels import saxpy

THREADS = 8
REFUSAL = "only one Profiler may be active in a process"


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


@pytest.mark.hardware
def test_two_profilers_started_together_refuse_one_by_name() -> None:
    barrier = threading.Barrier(2)
    attempted = threading.Event()

    def hold_profiler(_: int) -> str:
        barrier.wait()
        try:
            with Profiler(features=Profiler.Feature.SPANS):
                attempted.wait(timeout=30)
                return "entered"
        except RuntimeError as error:
            attempted.set()
            return str(error)

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = sorted(pool.map(hold_profiler, range(2)))
    assert outcomes == ["entered", REFUSAL]
