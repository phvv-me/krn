"""A call binds a type parameter by keyword, `kernel(x, out, A=T.f16)`, or by passing the type to a parameter annotated
`type[A]`: two specializations of one kernel, one per type, each equal to NumPy on every device `krn.devices()` lists.
A keyword that names no type parameter of the kernel, and a value that is not a number type, are refused by name."""

import numpy as np
import pytest

import krn
from krn import types as T

from ..kernels import type_arguments as kernels
from ..kernels import type_parameters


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


def test_a_type_passed_as_an_argument_gives_its_own_specialization_equal_to_numpy_on_every_device() -> None:
    x = np.random.default_rng(3).standard_normal(300).astype(np.float32)
    for device in krn.devices():
        narrow, wide = np.zeros_like(x), np.zeros_like(x)
        type_parameters.round_trip_typed[device](x, narrow, narrow_type=T.f16)
        type_parameters.round_trip_typed[device](x, wide, narrow_type=T.f32)
        np.testing.assert_array_equal(narrow, x.astype(np.float16).astype(np.float32), err_msg=f"f16 on {device}")
        np.testing.assert_array_equal(wide, x, err_msg=f"f32 on {device}")
        with pytest.raises(TypeError, match=r"takes a number type such as T\.f32"):
            type_parameters.round_trip_typed[device](x, wide, narrow_type=2.0)
