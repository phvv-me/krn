"""A call binds a type parameter by keyword, `kernel(x, out, A=T.f16)`: two specializations of one kernel, one per type
argument, each equal to NumPy on every device `krn.devices()` lists, and a keyword that names no type parameter of the
kernel is refused by name."""

import numpy as np
import pytest

import krn
from krn import types as T
from tests.kernels import type_arguments as kernels


def test_each_type_argument_gives_its_own_specialization_equal_to_numpy_on_every_device() -> None:
    x = np.random.default_rng(3).standard_normal(300).astype(np.float32)
    for device in krn.devices():
        narrow = np.zeros_like(x)
        kernels.round_trip[device](x, narrow, A=T.f16)
        np.testing.assert_array_equal(narrow, x.astype(np.float16).astype(np.float32), err_msg=f"A=f16 on {device}")
        wide = np.zeros_like(x)
        kernels.round_trip[device](x, wide, A=T.f32)
        np.testing.assert_array_equal(wide, x, err_msg=f"A=f32 on {device}")


def test_a_keyword_that_names_no_type_parameter_is_refused_by_name() -> None:
    x = np.zeros(4, np.float32)
    for device in krn.devices():
        with pytest.raises(TypeError, match="unexpected keyword argument 'B'"):
            kernels.round_trip[device](x, np.zeros(4, np.float32), B=T.f16)
