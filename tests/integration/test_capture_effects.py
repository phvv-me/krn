"""What a kernel may read at capture, on every device `krn.devices()` lists. A module constant that holds a number is
read as its value, and module state that a kernel mutates is refused by name with what to pass instead. The standard
library has no kernel equivalent, so `random.random()` is refused by name. A `Const` field is frozen, so assigning
to it is refused with the field's path. Each refusal is raised at capture, before any device runs, and each kernel
is refused on every device the same way."""

import random

import numpy as np
import pytest

import krn
from krn import Const, Vector, items, kernel, struct
from krn import types as T
from krn.errors import CaptureError

from ..kernels import limits_callers

SCALE = 3.0
COUNT = [0]


@kernel
def reads_module_variable(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] * SCALE


@kernel
def mutates_module_list(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        COUNT[0] += 1
        out[i] = x[i]


@kernel
def calls_the_standard_library(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] * random.random()


@struct
class Shape:
    rows: Const[int] = 4


@kernel
def assigns_a_const_field(c: Shape, x: Vector[T.f32], out: Vector[T.f32]) -> None:
    c.rows = 5
    for i in items(x.shape[0]):
        out[i] = x[i]


def test_a_module_constant_is_read_and_mutated_module_state_is_refused_by_name_on_every_device() -> None:
    x = np.array([1.0, 2.0], np.float32)
    for device in krn.devices():
        scaled = np.zeros(2, np.float32)
        reads_module_variable[device](x, scaled)
        np.testing.assert_array_equal(scaled, x * np.float32(SCALE))

        with pytest.raises(CaptureError, match=r"module variable `COUNT` is not visible in a kernel") as mutated:
            mutates_module_list[device](x, np.zeros(2, np.float32))
        assert COUNT == [0], (device.target.arch, COUNT)
        assert "pass it as an argument" in str(mutated.value), str(mutated.value)


def test_a_constant_imported_from_a_sibling_module_is_read_on_every_device() -> None:
    x = np.array([1.0, 2.0, -4.0], np.float32)
    for device in krn.devices():
        out = np.zeros(3, np.float32)
        limits_callers.shifted[device](x, out)
        np.testing.assert_array_equal(out, x * np.float32(3) + np.float32(-2.5), err_msg=device.target.arch)


def test_the_standard_library_is_refused_by_name_and_a_const_field_stays_frozen_on_every_device() -> None:
    x = np.array([1.0, 2.0], np.float32)
    for device in krn.devices():
        with pytest.raises(CaptureError, match=r"the standard library is not available in a kernel") as stdlib:
            calls_the_standard_library[device](x, np.zeros(2, np.float32))
        assert "random.random(...)" in str(stdlib.value), str(stdlib.value)

        with pytest.raises(CaptureError, match=r"cannot assign to `c\.rows`"):
            assigns_a_const_field[device](Shape(), x, np.zeros(2, np.float32))
