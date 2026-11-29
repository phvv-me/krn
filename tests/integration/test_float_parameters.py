import numpy as np

import krn
from krn import Vector, items, kernel
from krn import types as T


@kernel
def scaled(x: Vector[T.f32], out: Vector[T.f32], factor: float = 2.0) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] * factor


@kernel
def shifted(x: Vector[T.f32], out: Vector[T.f32], by: float, steps: int) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] + by * steps


def test_a_float_parameter_is_a_runtime_scalar_on_every_device() -> None:
    """A parameter annotated `float` takes its default, a Python float by position or keyword and a NumPy scalar, and
    multiplies as a literal of the tensor's type would, on a device with a 64-bit float and on one without."""
    line = np.arange(8, dtype=np.float32)
    for device in krn.devices():
        x = krn.tensor(line, device=device)
        out = krn.zeros(8, dtype=T.f32, device=device)
        scaled(x, out)
        np.testing.assert_allclose(out.numpy(), 2 * line, err_msg=f"the default on {device}")
        scaled(x, out, 3.0)
        np.testing.assert_allclose(out.numpy(), 3 * line, err_msg=f"by position on {device}")
        scaled(x, out, factor=0.5)
        np.testing.assert_allclose(out.numpy(), 0.5 * line, err_msg=f"by keyword on {device}")
        scaled(x, out, np.float32(1.5))
        np.testing.assert_allclose(out.numpy(), 1.5 * line, err_msg=f"a float32 scalar on {device}")
        shifted(x, out, 0.25, 4)
        np.testing.assert_allclose(out.numpy(), line + 1.0, err_msg=f"beside an int on {device}")
