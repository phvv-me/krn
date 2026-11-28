"""Errors on every device `krn.devices()` lists: a handler inside a kernel recovers its failing lanes, an uncaught
device error is raised bare while the other lanes keep their writes, several uncaught errors arrive as one group,
integer overflow is checked, and a refused `bool` annotation is named at capture."""

import numpy as np
import pytest

import krn
from krn import Items, Matrix, Vector, block, grid, kernel
from krn import types as T
from krn.errors import CaptureError, KernelErrorGroup

LANES = 300


@kernel
def recover(x: Vector[T.f32], y: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            if x[i] == 0.0:
                raise ValueError("zero input")
            y[i] = 1.0 / x[i]
        except ValueError:
            y[i] = -1.0


@kernel
def uncaught(x: Vector[T.f32], y: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        y[i] = 10.0
        if x[i] < 0.0:
            raise ValueError("negative input")
        y[i] = 20.0


@kernel
def negatives(x: Vector[T.f32], y: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        y[i] = 10.0
        if x[i] < 0.0:
            raise ValueError(f"negative input {x[i]:g}")
        y[i] = 20.0


@kernel
def double(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        out[i] = x[i] * 2


@kernel
def takes_a_bool(x: Vector[T.f32], flag: bool) -> None:
    i = grid.thread_rank()
    if i < x.shape[0] and flag:
        x[i] = 0.0


def test_a_handler_inside_the_kernel_recovers_each_failing_lane_on_every_device() -> None:
    x = np.tile(np.array([2.0, 0.0, 4.0, 8.0], np.float32), LANES // 4)
    for device in krn.devices():
        y = krn.zeros(LANES, dtype=T.f32, device=device)
        recover(krn.tensor(x, device=device), y, launch=Items(LANES))
        np.testing.assert_array_equal(y.numpy(), np.tile([0.5, -1.0, 0.25, 0.125], LANES // 4))


def test_one_uncaught_error_is_raised_bare_and_the_other_lanes_keep_their_writes_on_every_device() -> None:
    x = np.ones(LANES, np.float32)
    x[1] = -2.0
    for device in krn.devices():
        y = krn.zeros(LANES, dtype=T.f32, device=device)
        with pytest.raises(ValueError) as caught:
            uncaught(krn.tensor(x, device=device), y, launch=Items(LANES))
            device.sync()
        assert str(caught.value) == "negative input"
        np.testing.assert_array_equal(y.numpy(), np.where(x < 0, 10.0, 20.0))


def test_several_uncaught_errors_arrive_as_one_group_with_their_count_on_every_device() -> None:
    x = np.ones(LANES, np.float32)
    x[[1, 3]] = [-2.0, -3.0]
    for device in krn.devices():
        y = krn.zeros(LANES, dtype=T.f32, device=device)
        with pytest.raises(KernelErrorGroup) as caught:
            negatives(krn.tensor(x, device=device), y, launch=Items(LANES))
            device.sync()
        assert caught.value.total_observed == 2
        assert sorted(str(member) for member in caught.value.exceptions) == ["negative input -2", "negative input -3"]


def test_an_integer_product_that_leaves_its_type_wraps_on_every_device() -> None:
    x = np.array([2**30, 3], np.int32)
    with np.errstate(over="ignore"):
        wrapped = x * np.int32(2)
    for device in krn.devices():
        out = krn.zeros(2, dtype=T.i32, device=device)
        double(krn.tensor(x, device=device), out, launch=Items(2))
        device.sync()
        np.testing.assert_array_equal(out.numpy(), wrapped)


@kernel
def tile_mask_in_if(x: Matrix[T.f32], y: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 256)
    if x[rows, cols] > 0.0:
        y[rows, cols] = x[rows, cols]


@kernel
def int_base_float_power(e: Vector[T.f32], out: Vector[T.f32]) -> None:
    out[0] = 2 ** e[0]


def test_a_store_in_an_if_on_a_tile_is_refused_by_name_on_every_device() -> None:
    x = np.ones((5, 256), np.float32)
    for device in krn.devices():
        with pytest.raises(CaptureError, match="an `if` on a tile selects values, so its arms only assign names"):
            tile_mask_in_if[device](x, np.zeros_like(x))


def test_an_integer_base_with_a_float_exponent_advises_converting_the_base_on_every_device() -> None:
    for device in krn.devices():
        with pytest.raises(CaptureError, match="convert the base to a float first"):
            int_base_float_power(
                krn.tensor(np.ones(4, np.float32), device=device),
                krn.zeros(4, dtype=T.f32, device=device),
                launch=Items(4),
            )


def test_a_bool_annotation_is_refused_at_capture_by_name() -> None:
    with pytest.raises(CaptureError, match="unsupported annotation `bool`"):
        takes_a_bool(np.ones(4, np.float32), True)
