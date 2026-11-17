"""Exits that could strand a block barrier, on every device `krn.devices()` lists.

A raise that only some lanes reach before a barrier is refused at capture and names its source line; a barrier inside a
`try` region is refused by name. A raise on a path every lane takes before the barrier, or after the last barrier, is
admitted and runs.
"""

import re

import numpy as np
import pytest

import krn
from krn import Items, Vector, block, items, kernel
from krn import types as T
from krn.errors import CaptureError


@kernel
def raise_before_barrier(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x):
        if i < 3:
            raise ValueError("early")
        block.sync()
        out[i] = x[i]


@kernel
def barrier_in_try(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x):
        try:
            block.sync()
            out[i] = x[i]
        except ValueError:
            out[i] = 0.0


@kernel
def uniform_raise_before_barrier(x: Vector[T.f32], out: Vector[T.f32], n: int) -> None:
    if n == 0:
        raise ValueError("early")
    block.sync()
    for i in items(x):
        out[i] = x[i]


@kernel
def raise_after_last_barrier(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    block.sync()
    for i in items(x):
        if x[i] < 0.0:
            raise ValueError("negative")
        out[i] = x[i]


def test_a_raise_that_some_lanes_reach_before_a_barrier_is_refused_on_every_device() -> None:
    x = np.arange(4, dtype=np.float32) + 1
    for device in krn.devices():
        with pytest.raises(
            CaptureError, match=re.escape("this raise can end some lanes of a block while the others wait")
        ):
            raise_before_barrier[device](
                krn.tensor(x, device=device), krn.zeros(4, dtype=T.f32, device=device), launch=Items(4)
            )


def test_a_barrier_inside_a_try_region_is_refused_by_name_on_every_device() -> None:
    x = np.arange(4, dtype=np.float32) + 1
    for device in krn.devices():
        with pytest.raises(CaptureError, match=re.escape("a barrier inside a try region is not admitted")):
            barrier_in_try[device](
                krn.tensor(x, device=device), krn.zeros(4, dtype=T.f32, device=device), launch=Items(4)
            )


def test_an_exit_on_a_uniform_path_or_after_the_last_barrier_is_admitted_and_runs_on_every_device() -> None:
    x = np.arange(4, dtype=np.float32) + 1
    for device in krn.devices():
        out = krn.zeros(4, dtype=T.f32, device=device)
        uniform_raise_before_barrier[device](krn.tensor(x, device=device), out, 1, launch=Items(4))
        np.testing.assert_array_equal(out.numpy(), x, err_msg=device.target.arch)
    signed = np.array([1.0, 2.0, -3.0, 4.0], np.float32)
    for device in krn.devices():
        out = krn.zeros(4, dtype=T.f32, device=device)
        with pytest.raises(ValueError) as caught:
            raise_after_last_barrier[device](krn.tensor(signed, device=device), out, launch=Items(4))
            device.sync()
        assert str(caught.value).splitlines()[0] == "negative", device.target.arch
        np.testing.assert_array_equal(out.numpy(), [1.0, 2.0, 0.0, 4.0], err_msg=device.target.arch)
