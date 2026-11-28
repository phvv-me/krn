"""A profile captured on one thread while another thread launches on its own stream, on every device `krn.devices()`
lists. The launch on the other thread matches NumPy, and the profile names the card: on a GPU its hardware_id is that
device's token, and on the CPU device it is not the CPU's token, since the profiler reads the GPU.

CUDA expectations, for the card round (item 3 of card-pack-16): on silo and pedro-cvlab the profile's hardware_id is the
card's token and is not empty, so the CUPTI probe and the NVML sample read the card while the other thread launches.
The profiled window and the other thread's launch are not forced to overlap, so the claim is that neither changes the
other's result or the profile's identity."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

import krn
from krn import Items, Vector, items, kernel
from krn import types as T
from krn.facts.targets import CPU
from krn.profile import Profile, Profiler
from krn.runtime.host import Device

N = 1 << 18  # 1 MiB of float32 per tensor


@kernel
def affine(x: Vector[T.f32], y: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        y[i] = 2.0 * x[i] + 1.0


def _profile_the_device(device: Device) -> Profile:
    _, profile = Profiler.capture(device.sync)
    return profile


def _launch_and_read(device: Device, source) -> np.ndarray:
    launch = device.launcher(affine, Items(N))
    stream = device.stream()
    with stream:
        out = krn.empty(N, dtype=T.f32, device=device)
        launch(source, out)
    stream.record().wait()
    return out.numpy()


def test_a_profile_on_one_thread_while_another_launches_matches_numpy_on_every_device() -> None:
    host = np.arange(N, dtype=np.float32)
    for device in krn.devices():
        source = krn.tensor(host, device=device)
        with ThreadPoolExecutor(max_workers=2) as pool:
            profiling = pool.submit(_profile_the_device, device)
            launching = pool.submit(_launch_and_read, device, source)
            profile = profiling.result(timeout=120)  # a failure in either thread is raised here, never lost
            got = launching.result(timeout=120)
        np.testing.assert_array_equal(got, 2.0 * host + 1.0, err_msg=str(device))
        if isinstance(device.target, CPU):
            assert profile.hardware_id != device.token, device
        else:
            assert profile.hardware_id == device.token, device
