"""The operation core's abilities for the group migration, each on a small operation of `operation_core`: a printed row
takes the default each target gives an omitted parameter, a builder decides what an omitted argument means, a printed
name is accepted without a catalog row, the collectives pass reads the flag the operation declares, and a plain body
holds a bounded loop and a while loop. A bitcast between f32 and u32 is not in krn, so it has no case."""

import numpy as np
import pytest

import krn
from krn import Items
from krn.compiler.boundary import BoundaryError
from krn.debug import capture
from krn.errors import CaptureError
from krn.facts.targets import Apple
from tests.kernels import math_callers
from tests.kernels import operation_core_callers as callers


def _lanes() -> np.ndarray:
    return np.linspace(0.5, 200.0, 64, dtype=np.float32)


def test_a_printed_row_takes_the_default_each_target_gives_on_every_device() -> None:
    x = _lanes()
    for device in krn.devices():
        out = np.zeros_like(x)
        callers.entry_default[device](x, out, launch=Items(len(x)))
        assert np.array_equal(out, np.fmod(x, np.float32(device.target.warp_size))), (device, out[:4])


def test_an_argument_the_call_gives_replaces_the_default_on_every_device() -> None:
    x = _lanes()
    for device in krn.devices():
        out = np.zeros_like(x)
        callers.entry_explicit[device](x, out, launch=Items(len(x)))
        assert np.array_equal(out, np.fmod(x, np.float32(5.0))), (device, out[:4])


def test_a_builder_decides_what_an_omitted_argument_means_on_every_device() -> None:
    x = _lanes()
    for device in krn.devices():
        doubled = np.zeros_like(x)
        callers.entry_scale_default[device](x, doubled, launch=Items(len(x)))
        assert np.array_equal(doubled, x * np.float32(2.0)), device
        tripled = np.zeros_like(x)
        callers.entry_scale_factor[device](x, tripled, launch=Items(len(x)))
        assert np.array_equal(tripled, x * np.float32(3.0)), device


def test_a_scalar_apple_specialization_of_cbrt_runs_on_the_apple_device() -> None:
    x = _lanes()
    for device in krn.devices():
        if isinstance(device.target, Apple):
            out = np.zeros_like(x)
            math_callers.entry_cbrt[device](x, out, launch=Items(1))
            assert np.allclose(out[0], np.cbrt(x[0]), rtol=1e-5), (device, out[0], x[0])


def test_a_bounded_loop_and_a_while_loop_run_in_a_plain_body_on_every_device() -> None:
    x = _lanes()
    for device in krn.devices():
        out = np.zeros_like(x)
        callers.entry_halve[device](x, out, launch=Items(len(x)))
        assert np.array_equal(out, x / np.float32(16.0)), device


def test_a_none_argument_takes_the_default_of_its_parameter_on_every_device() -> None:
    x = _lanes()
    for device in krn.devices():
        out = np.zeros_like(x)
        callers.entry_scale_none[device](x, out, launch=Items(len(x)))
        assert np.array_equal(out, x * np.float32(2.0)), device


def test_a_printed_name_its_printer_does_not_spell_is_refused_at_capture_on_every_device() -> None:
    for device in krn.devices():
        with pytest.raises(CaptureError, match="join_lanes"):
            capture(callers.entry_join_once, target=device)


def test_a_collective_declared_by_an_operation_is_refused_when_some_threads_skip_it() -> None:
    x = _lanes()
    for device in krn.devices():
        out = np.zeros_like(x)
        with pytest.raises((CaptureError, BoundaryError), match=r"join_lanes|block\.test_join"):
            callers.entry_join_divergent[device](x, out, launch=Items(len(x)))
