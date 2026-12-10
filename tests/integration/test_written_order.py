import numpy as np
import pytest

import krn
from krn import Vector, items, kernel
from krn import types as T
from krn.errors import TargetError


@kernel
def associativity(a: Vector[T.f64], b: Vector[T.f64], c: Vector[T.f64], out: Vector[T.f64]) -> None:
    for _ in items(1):
        out[0] = (a[0] + b[0]) + c[0]
        out[1] = a[0] + (b[0] + c[0])


def test_the_written_order_of_an_f64_sum_is_the_order_that_runs_on_every_device() -> None:
    for device in krn.devices():
        with device:
            a, b, c = (krn.tensor(np.array([value], np.float64), device=device) for value in (1e16, -1e16, 1.0))
            out = krn.empty(2, dtype=T.f64, device=device)
            if device.target.arch == "apple_m4":
                with pytest.raises(TargetError, match="f64 is not available on apple_m4"):
                    associativity(a, b, c, out)
                continue
            associativity(a, b, c, out)
            np.testing.assert_array_equal(out.numpy(), [1.0, 0.0], err_msg=str(device.target.arch))
