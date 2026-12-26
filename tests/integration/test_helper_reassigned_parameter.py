import numpy as np

import krn
from krn import Items, Matrix, Vector, bounded, kernel
from krn import types as T


@kernel
def capacity_reassigned_once(x: Matrix[T.f32], out: Vector[T.f32], width: int) -> None:
    width = width
    out[0:1] = x[0, bounded(0, x.shape[1], width)].sum(keepdims=True)


@kernel
def call_capacity(x: Matrix[T.f32], out: Vector[T.f32]) -> None:
    capacity_reassigned_once(x, out, 8)


def test_a_literal_reassigned_once_outside_a_loop_still_folds_as_a_capacity_on_every_device() -> None:
    x = np.ones((4, 16), np.float32)
    for device in krn.devices():
        with device:
            out = krn.zeros((1,), dtype=T.f32, device=device)
            call_capacity(krn.tensor(x, device=device), out, launch=Items(1))
            np.testing.assert_array_equal(out.numpy(), [8.0], err_msg=device.target.arch)
