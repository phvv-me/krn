"""The exact failure set of the public API on every device `krn.devices()` lists: each misuse below raises its own named
error, with the class and the named parts the contract requires (rule 14: the target, the feature, why, and what to do
instead; a dtype mismatch names the argument and both types). A bool `warp.sum`, which the catalog refuses by name on
every target, is the row no device may run quietly. The launch-limit and placement rows are in test_launch_limits.py
(runtime's, moved there by the manager's ruling, 2026-11-13). A device that does neither fails its row; no row is
skipped."""

import numpy as np
import pytest

import krn
from krn import Blocks, Vector, grid, kernel, warp
from krn import types as T
from krn.errors import ConstantOverflowError, SettingError, TargetError, UnknownName


@kernel
def unknown(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    out[i] = missing_helper(x[i])  # noqa: F821 the name is undefined on purpose: the case is the unknown name


@kernel
def literal_too_wide(out: Vector[T.u8]) -> None:
    i = grid.thread_rank()
    out[i] = T.u8(300)


@kernel
def copy_f32(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    out[i] = x[i]


@kernel
def bool_sum(x: Vector[T.u1], out: Vector[T.u1]) -> None:
    i = grid.thread_rank()
    out[i] = warp.sum(x[i])


def test_an_unknown_name_is_an_unknown_name_error_on_every_device() -> None:
    for device in krn.devices():
        x, out = np.ones(32, np.float32), np.zeros(32, np.float32)
        with pytest.raises(UnknownName) as info:
            unknown[device](x, out, launch=Blocks(1, threads=32))
        assert info.value.name == "missing_helper", device


def test_a_literal_outside_its_type_is_a_constant_overflow_on_every_device() -> None:
    for device in krn.devices():
        with pytest.raises(ConstantOverflowError, match="300 does not fit u8"):
            literal_too_wide[device](np.zeros(32, np.uint8), launch=Blocks(1, threads=32))


def test_an_argument_of_the_wrong_dtype_names_the_parameter_and_both_types_on_every_device() -> None:
    for device in krn.devices():
        with pytest.raises(TypeError, match="`x` is declared f32 and its argument is i32"):
            copy_f32[device](np.ones(32, np.int32), np.zeros(32, np.float32), launch=Blocks(1, threads=32))


def test_an_unknown_numerics_setting_is_a_setting_error_naming_the_setting() -> None:
    with pytest.raises(SettingError, match=r"numerics\.reproducibility='bogus'"):
        krn.configure(reproducibility="bogus")


def test_a_bool_warp_sum_is_refused_by_name_on_every_device() -> None:
    for device in krn.devices():
        with pytest.raises(TargetError) as info:
            bool_sum[device](np.ones(32, np.bool_), np.zeros(32, np.bool_), launch=Blocks(1, threads=32))
        assert "warp.sum" in info.value.feature and "bool" in info.value.reason, device
        assert info.value.instead, device
