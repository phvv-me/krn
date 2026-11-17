"""Streams and events across threads on every device `krn.devices()` lists: a stream made and used on each of several
threads keeps its own results, an event recorded on one thread is awaited on another before the result is read, and a
device sync after other threads have queued their launches raises no failure and leaves every output complete."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

import krn
from krn import Items, T, host
from tests.helpers.example_kernels import saxpy

THREADS = 8
N = 64
X = np.arange(N, dtype=np.float32)


def _stream_per_thread(device: host.Device) -> list[np.ndarray]:
    launcher = device.launcher(saxpy, Items(N))

    def worker(index: int) -> np.ndarray:
        dx, dy = krn.tensor(X, device=device), krn.tensor(np.full(N, index, np.float32), device=device)
        stream = device.stream()
        with stream:
            launcher(T.f32(2.5), dx, dy)
        stream.record().wait()
        return dy.numpy()

    with ThreadPoolExecutor(max_workers=THREADS) as pool:
        return list(pool.map(worker, range(THREADS)))


def _awaited_on_another_thread(device: host.Device) -> np.ndarray:
    launcher = device.launcher(saxpy, Items(N))
    dx, dy = krn.tensor(X, device=device), krn.tensor(np.ones(N, np.float32), device=device)
    stream = device.stream()
    with stream:
        launcher(T.f32(2.5), dx, dy)
    event = stream.record()

    def reader() -> np.ndarray:
        event.wait(timeout=60)
        return dy.numpy()

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(reader).result()


def _sync_after_other_threads_launch(device: host.Device) -> list[np.ndarray]:
    """Each thread queues one launch and keeps its output; the device sync runs after they have all returned, and every
    output is read after it. Whether a launch is still queued when the sync starts depends on the device, so the claim
    is only that the sync raises nothing and each output is complete once it returns."""
    launcher = device.launcher(saxpy, Items(N))

    def launch(index: int) -> tuple[host.Stream, krn.Tensor]:
        dx, dy = krn.tensor(X, device=device), krn.tensor(np.full(N, index, np.float32), device=device)
        stream = device.stream()
        with stream:
            launcher(T.f32(2.5), dx, dy)
        return stream, dy

    with ThreadPoolExecutor(max_workers=THREADS) as pool:
        launched = list(pool.map(launch, range(THREADS)))
    device.sync()
    for stream, _ in launched:
        stream.record().wait()
    return [dy.numpy() for _, dy in launched]


def test_a_stream_per_thread_keeps_its_own_results() -> None:
    for device in krn.devices():
        for index, got in enumerate(_stream_per_thread(device)):
            np.testing.assert_allclose(got, np.float32(2.5) * X + index, rtol=1e-5, atol=1e-6)


def test_an_event_recorded_on_one_thread_is_awaited_on_another_before_the_result_is_read() -> None:
    for device in krn.devices():
        np.testing.assert_allclose(_awaited_on_another_thread(device), np.float32(2.5) * X + 1, rtol=1e-5, atol=1e-6)


def test_a_device_sync_after_other_threads_launch_raises_nothing_and_every_output_is_complete() -> None:
    for device in krn.devices():
        for index, got in enumerate(_sync_after_other_threads_launch(device)):
            np.testing.assert_allclose(got, np.float32(2.5) * X + index, rtol=1e-5, atol=1e-6)
