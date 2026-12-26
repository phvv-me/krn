import numpy as np

import krn
from krn import Items, Vector, items, kernel
from krn import types as T

N = 1 << 16
NBYTES = 4 * N


@kernel
def affine(x: Vector[T.f32], y: Vector[T.f32]) -> None:
    for i in items(x):
        y[i] = 2.0 * x[i] + 1.0


def test_a_copy_on_a_second_stream_holds_the_bytes_written_on_the_first_on_every_device() -> None:
    host = np.arange(N, dtype=np.float32)
    for device in krn.devices():
        launch = device.launcher(affine, Items(N))
        writer = device.stream()
        with writer:
            src = krn.empty(N, dtype=T.f32, device=device)
            launch(krn.tensor(host, device=device), src)
        copier = device.stream()
        with copier:
            dst = krn.empty(N, dtype=T.f32, device=device)
            device.copy_bytes(dst, src, NBYTES, after=writer.record()).wait()
        np.testing.assert_array_equal(dst.numpy(), 2.0 * host + 1.0, err_msg=str(device))
