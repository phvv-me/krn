"""Unannotated parameters on a device: each call binds the dtype and rank of its arguments, a Python number adopts
the type it meets at each use, and an argument with no type to infer is refused by name."""

import numpy as np
import pytest

import krn
from krn.errors import CaptureError
from tests.kernels import returned_arrays as kernels


@pytest.mark.parametrize("dtype", [np.uint32, np.int64])
def test_metal_each_element_type_gets_its_own_specialization(dtype: type) -> None:
    x = np.arange(64, dtype=dtype)
    out = np.zeros(64, dtype)
    kernels.scale_by_integer(x, out, 3)
    np.testing.assert_array_equal(out, x * dtype(3))


def test_metal_an_integer_and_a_float_scalar_give_their_own_results() -> None:
    rng = np.random.default_rng(1)
    x, y = rng.random(100, dtype=np.float32), rng.random(100, dtype=np.float32)
    np.testing.assert_array_equal(kernels.scaled_simt(2, x, y).numpy(), np.float32(2) * x + y)
    np.testing.assert_array_equal(kernels.scaled_simt(2.0, x, y).numpy(), np.float32(2.0) * x + y)


def test_metal_a_device_tensor_binds_its_element_type_and_rank_from_the_call(device: krn.host.Device) -> None:
    x = krn.tensor(np.arange(16, dtype=np.uint32), device=device)
    out = krn.empty(16, dtype=krn.T.u32, device=device)
    kernels.scale_by_integer(x, out, 5)
    np.testing.assert_array_equal(out.numpy(), np.arange(16, dtype=np.uint32) * np.uint32(5))


def test_an_argument_with_no_type_to_infer_is_refused_by_name() -> None:
    out = np.zeros(4, np.uint32)
    with pytest.raises(CaptureError, match="needs a type annotation: its argument is not a NumPy array"):
        kernels.scale_by_integer(np.arange(4, dtype=np.uint32), out, "3")


def test_metal_a_python_number_that_does_not_fit_the_type_it_adopts_names_the_parameter() -> None:
    data, out = np.arange(4, dtype=np.uint8), np.zeros(4, np.uint8)
    with pytest.raises(OverflowError, match=r"`k` of scale_by_integer\(\) takes u8, and 300 does not fit it"):
        kernels.scale_by_integer(data, out, 300)
    np.testing.assert_array_equal(out, np.zeros(4, np.uint8))
