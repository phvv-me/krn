"""Capture-time `match` on every device `krn.devices()` lists: each accepted pattern selects the arm Python selects,
a guard that fails falls through, and a match with no arm does nothing. A pattern the capture does not admit is
refused by name, and the refusal lists the forms that are admitted.
"""

import re

import numpy as np
import pytest

import krn
from krn import Vector, items, kernel, target, targets
from krn import types as T
from krn.errors import CaptureError

ADMITTED = "supported: literal, dtype, `None`/`True`/`False`, `|`, `as`, `_`, and target classes without arguments"


@kernel
def literal_arms(out: Vector[T.u32]) -> None:
    for i in items(out.shape[0]):
        match 3:
            case 1 | 2:
                out[i] = 10
            case 3 | 4:
                out[i] = 30
            case _:
                out[i] = 99


@kernel
def as_binding_and_guard(out: Vector[T.u32]) -> None:
    for i in items(out.shape[0]):
        match 5:
            case 4 | 5 as k if k > 9:
                out[i] = 1
            case 4 | 5 as k if k > 4:
                out[i] = k
            case _:
                out[i] = 0


@kernel
def bare_name(out: Vector[T.u32]) -> None:
    for i in items(out.shape[0]):
        match 7:
            case v if v > 9:
                out[i] = 1
            case v:
                out[i] = v


@kernel
def singletons(out: Vector[T.u32]) -> None:
    for i in items(out.shape[0]):
        match True:
            case False:
                out[i] = 1
            case True:
                out[i] = 2
        match 3:
            case None:
                out[i] = out[i] + 10
            case _:
                out[i] = out[i] + 100


@kernel
def no_arm(out: Vector[T.u32]) -> None:
    for i in items(out.shape[0]):
        match 3:
            case 1:
                out[i] = 1


@kernel
def dtype_arm[F: T.fp](x: Vector[F], bits: Vector[T.u32]) -> None:
    for i in items(bits.shape[0]):
        match x.dtype:
            case T.f16 | T.bf16:
                bits[i] = 16
            case _:
                bits[i] = 32


@kernel
def target_arm(out: Vector[T.u32]) -> None:
    for i in items(out.shape[0]):
        match target:
            case targets.NV():
                out[i] = 2
            case _:
                out[i] = 3


@kernel
def dict_pattern(out: Vector[T.u32]) -> None:
    for i in items(out.shape[0]):
        match 1:
            case {"a": v}:
                out[i] = v
            case _:
                out[i] = 0


@kernel
def string_pattern(out: Vector[T.u32]) -> None:
    for i in items(out.shape[0]):
        match 1:
            case "a":
                out[i] = 1
            case _:
                out[i] = 0


@kernel
def sequence_pattern(out: Vector[T.u32]) -> None:
    for i in items(out.shape[0]):
        match 1:
            case [a, b]:
                out[i] = a + b
            case _:
                out[i] = 0


@kernel
def sequence_subject(out: Vector[T.u32]) -> None:
    for i in items(out.shape[0]):
        match (1, 2):
            case _:
                out[i] = 1


@kernel
def class_with_arguments(out: Vector[T.u32]) -> None:
    for i in items(out.shape[0]):
        match target:
            case targets.NV(1):
                out[i] = 1
            case _:
                out[i] = 0


def test_each_admitted_pattern_selects_the_arm_python_selects_on_every_device() -> None:
    for device in krn.devices():
        out = np.zeros(4, np.uint32)
        literal_arms[device](out)
        np.testing.assert_array_equal(out, [30] * 4, err_msg=str(device.target.arch))

        out = np.zeros(4, np.uint32)
        as_binding_and_guard[device](out)
        np.testing.assert_array_equal(out, [5] * 4, err_msg=str(device.target.arch))

        out = np.zeros(4, np.uint32)
        bare_name[device](out)
        np.testing.assert_array_equal(out, [7] * 4, err_msg=str(device.target.arch))

        out = np.zeros(4, np.uint32)
        singletons[device](out)
        np.testing.assert_array_equal(out, [102] * 4, err_msg=str(device.target.arch))

        out = np.zeros(4, np.uint32)
        no_arm[device](out)
        np.testing.assert_array_equal(out, [0] * 4, err_msg=str(device.target.arch))

        for dtype, bits in [(np.float16, 16), (np.float32, 32)]:
            out = np.zeros(4, np.uint32)
            dtype_arm[device](np.zeros(2, dtype), out)
            np.testing.assert_array_equal(out, [bits] * 4, err_msg=str(device.target.arch))

        out = np.zeros(4, np.uint32)
        target_arm[device](out)
        arm = 2 if isinstance(device.target, targets.NV) else 3
        np.testing.assert_array_equal(out, [arm] * 4, err_msg=str(device.target.arch))


def test_each_pattern_the_capture_does_not_admit_is_refused_by_name_on_every_device() -> None:
    refusals = [
        (dict_pattern, re.escape("unsupported pattern `{'a': v}` in a capture-time match; " + ADMITTED)),
        (string_pattern, re.escape("a string pattern is not supported in a capture-time match; " + ADMITTED)),
        (sequence_pattern, re.escape("unsupported pattern `[a, b]` in a capture-time match; " + ADMITTED)),
        (class_with_arguments, re.escape("unsupported pattern `targets.NV(1)` in a capture-time match; " + ADMITTED)),
        (
            sequence_subject,
            re.escape("`(1, 2)` is a register sequence: unpack it with `a, b = ...` and match the parts"),
        ),
    ]
    for device in krn.devices():
        for kernel_fn, message in refusals:
            with pytest.raises(CaptureError, match=message):
                kernel_fn[device](np.zeros(4, np.uint32))
