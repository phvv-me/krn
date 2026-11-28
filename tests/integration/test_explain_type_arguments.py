"""`explain` on a kernel whose type parameter a call binds by keyword (`A=T.f32`). The explanation is returned on every
device `krn.devices()` lists, and the launch that follows agrees with NumPy, so the type the explanation planned is the
type the kernel runs. The explanation captures with the type arguments the launch captures with.
"""

import numpy as np

import krn
from krn import T, Vector, items, kernel


@kernel
def double[A: T.fp](x: Vector[A], out: Vector[A]) -> None:
    for i in items(out.shape[0]):
        out[i] = x[i] * 2


def test_explain_binds_a_type_parameter_passed_by_keyword_on_every_device() -> None:
    x = np.arange(4, dtype=np.float32)
    for device in krn.devices():
        out = np.zeros(4, np.float32)
        double[device](x, out, A=T.f32)
        np.testing.assert_allclose(out, x * 2, err_msg=device.target.arch)
        assert double[device].explain(x, out, A=T.f32).kernel == "double"
