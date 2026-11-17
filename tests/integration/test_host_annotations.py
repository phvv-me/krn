"""Annotations on the host launch path: a name undefined at launch reaches capture and is reported there with its file,
line and column, never as a bare NameError; a configuration struct defined after its kernel is read when the kernel
launches. Both hold on every device `krn.devices()` lists, through a launch and through `explain`."""

import re

import numpy as np
import pytest

import krn
from krn import Const, Vector, items, kernel, struct
from krn import types as T
from krn.errors import CaptureError


@kernel
def undefined_annotation(x: Vector[Nope], out: Vector[T.i32]) -> None:  # noqa: F821
    for i in items(out.shape[0]):
        out[i] = 1


@kernel
def configured(t: Later, x: Vector[T.i32], out: Vector[T.i32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] + t.n


@struct
class Later:
    n: Const[int] = 7


def test_an_undefined_annotation_is_reported_at_capture_with_its_location_on_every_device() -> None:
    located = re.compile(rf"{re.escape(__file__)}:\d+:\d+: error: undefined name `Nope`")
    for device in krn.devices():
        x = krn.tensor(np.zeros(4, np.int32), device=device)
        out = krn.empty(4, dtype=T.i32, device=device)
        with pytest.raises(CaptureError, match=located):
            undefined_annotation[device](x, out)
        with pytest.raises(CaptureError, match=located):
            undefined_annotation[device].explain(x, out)


def test_a_configuration_struct_defined_after_its_kernel_is_read_on_every_device() -> None:
    x = np.arange(5, dtype=np.int32)
    for device in krn.devices():
        tensor = krn.tensor(x, device=device)
        out = krn.empty(5, dtype=T.i32, device=device)
        configured[device](tensor, out)
        np.testing.assert_array_equal(out.numpy(), x + 7, err_msg=str(device.target.arch))
        configured[device][Later(n=3)](tensor, out)
        np.testing.assert_array_equal(out.numpy(), x + 3, err_msg=str(device.target.arch))
