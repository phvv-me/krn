"""A device function or operator chosen by a capture-time constant captures on every device `krn.devices()` lists, and a
choice made by a runtime value is refused by name there."""

import pytest

import krn
from krn.debug import capture
from krn.errors import CaptureError
from tests.kernels import operator_values as kernels


def test_an_operator_chosen_by_a_capture_time_constant_captures_on_every_device() -> None:
    for device in krn.devices():
        capture(kernels.by_constant, target=device.target)


def test_an_operator_chosen_by_a_runtime_value_is_refused_by_name_on_every_device() -> None:
    for device in krn.devices():
        with pytest.raises(CaptureError, match="a runtime condition cannot select"):
            capture(kernels.by_runtime, target=device.target)
