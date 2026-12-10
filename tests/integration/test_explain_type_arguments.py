import numpy as np

import krn
from krn import T, Vector, items, kernel


@kernel
def double[A: T.fp](x: Vector[A], out: Vector[A]) -> None:
    for i in items(out):
        out[i] = x[i] * 2


def test_explain_binds_a_type_parameter_passed_by_keyword_on_every_device() -> None:
    x = np.arange(4, dtype=np.float32)
    for device in krn.devices():
        with device:
            out = np.zeros(4, np.float32)
            double(x, out, A=T.f32)
            np.testing.assert_allclose(out, x * 2, err_msg=device.target.arch)
            assert double.explain(x, out, A=T.f32).kernel == "double"
