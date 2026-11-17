"""A tile result declared with an abstract number set, `Tile[FloatingPoint, L[2]]`, takes the element type its body
makes when that type is a float, on every device `krn.devices()` lists, and an integer body is refused by name."""

import numpy as np
import pytest

import krn
from krn.errors import CaptureError
from tests.kernels import float_sets as kernels


def test_a_float_body_under_the_float_set_annotation_matches_numpy_on_every_device() -> None:
    x = np.arange(16, dtype=np.float32).reshape(4, 4)
    for device in krn.devices():
        out = np.zeros((4, 4), np.float32)
        kernels.entry[device](x, out, launch=krn.Blocks(1))
        np.testing.assert_array_equal(out, x * np.float32(2), err_msg=f"doubled on {device}")


def test_an_integer_body_under_the_float_set_annotation_is_refused_by_name() -> None:
    x = np.arange(16, dtype=np.int32).reshape(4, 4)
    for device in krn.devices():
        with pytest.raises(CaptureError, match="is declared with an element type that is a float, but holds i32"):
            kernels.entry_integer[device](x, np.zeros((4, 4), np.int32), launch=krn.Blocks(1))


def test_a_float64_body_under_the_float_set_matches_numpy_or_is_refused_by_name_per_device() -> None:
    x = np.arange(16, dtype=np.float64).reshape(4, 4)
    for device in krn.devices():
        if krn.Feature.FLOAT64 in device.target.features:
            out = np.zeros((4, 4), np.float64)
            kernels.entry64[device](x, out, launch=krn.Blocks(1))
            np.testing.assert_array_equal(out, x * 2, err_msg=f"float64 on {device}")
        else:
            with pytest.raises(CaptureError, match=f"not available on {device.target.arch}"):
                kernels.entry64[device](x, np.zeros((4, 4), np.float64), launch=krn.Blocks(1))
