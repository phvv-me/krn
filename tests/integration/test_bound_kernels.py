"""A kernel defined in a struct binds the struct as `self` on every device `krn.devices()` lists, as a method does: the
call runs the struct's fields as runtime values, and a second receiver with another field takes effect."""

import numpy as np

import krn
from krn import T, Vector, items, kernel


@krn.struct
class Scale:
    factor: T.f32

    @kernel
    def apply(self, x: Vector[T.f32], out: Vector[T.f32]) -> None:
        for i in items(out.shape[0]):
            out[i] = x[i] * self.factor


def test_a_struct_kernel_binds_its_receiver_on_every_device() -> None:
    x = np.array([2, 3], np.float32)
    for device in krn.devices():
        out = krn.tensor(np.zeros(2, np.float32), device=device)
        Scale(factor=T.f32(2.0)).apply(krn.tensor(x, device=device), out)
        np.testing.assert_array_equal(out.numpy(), 2 * x)


def test_another_receiver_with_another_field_takes_effect_without_a_stale_value() -> None:
    x = np.array([2, 3], np.float32)
    for device in krn.devices():
        out = krn.tensor(np.zeros(2, np.float32), device=device)
        Scale(factor=T.f32(2.0)).apply(krn.tensor(x, device=device), out)
        Scale(factor=T.f32(5.0)).apply(krn.tensor(x, device=device), out)
        np.testing.assert_array_equal(out.numpy(), 5 * x)
