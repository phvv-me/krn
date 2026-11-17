"""A struct and two helpers imported through two modules, one helper under an alias: the struct is one object through
both imports, and each call runs the body its own name binds, on every device `krn.devices()` lists, against NumPy."""

import numpy as np

import krn
from krn import T, Vector, items, kernel
from tests.helpers.struct_bodies import Scale as ScaleA
from tests.helpers.struct_bodies import scaled as scaled_a
from tests.helpers.struct_reader import Scale as ScaleB
from tests.helpers.struct_reader import bias
from tests.helpers.struct_reader import scaled as scaled_b


@kernel
def sum_of_both_helpers(x: Vector[T.f32], out: Vector[T.f32], factor: T.f32) -> None:
    for i in items(out.shape[0]):
        out[i] = scaled_a(x[i], factor) + scaled_b(x[i], factor)


@kernel
def through_the_reader(x: Vector[T.f32], out: Vector[T.f32], factor: T.f32) -> None:
    for i in items(out.shape[0]):
        out[i] = bias(x[i], factor)


def test_one_struct_and_two_same_named_helpers_each_run_their_own_body_on_every_device() -> None:
    assert ScaleA is ScaleB
    x = np.array([2, 3], np.float32)
    for device in krn.devices():
        out = krn.tensor(np.zeros(2, np.float32), device=device)
        device.launcher(sum_of_both_helpers)(krn.tensor(x, device=device), out, T.f32(2.0))
        np.testing.assert_allclose(out.numpy(), x * 2.0 + (x + 2.0), rtol=1e-6)
        out = krn.tensor(np.zeros(2, np.float32), device=device)
        device.launcher(through_the_reader)(krn.tensor(x, device=device), out, T.f32(2.0))
        np.testing.assert_allclose(out.numpy(), x + 2.0, rtol=1e-6)
