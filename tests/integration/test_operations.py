"""Registered operations on every device `krn.devices()` lists: a refusal inside an expansion names the caller,
recursion is refused, an edited body is refused before capture, and a late registration reaches a launched kernel."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

import krn
from krn import Items
from krn._internals import operation
from krn.debug import capture
from krn.errors import CaptureError
from krn.facts.targets import AMD, CPU, NV, Apple, Intel
from tests.kernels import operation_bodies as bodies
from tests.kernels import operation_callers as callers


def test_a_refusal_inside_an_expansion_names_the_caller() -> None:
    for device in krn.devices():
        with pytest.raises(CaptureError) as refused:
            capture(callers.entry_bad, target=device)
        assert "operation_callers.py" in str(refused.value), str(refused.value)


def test_a_recursive_body_is_refused_on_every_device() -> None:
    for device in krn.devices():
        with pytest.raises(CaptureError, match="calls itself"):
            capture(callers.entry_loop, target=device)


def test_an_edited_body_is_refused_before_capture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    body_file = tmp_path / "edited_body.py"
    body_file.write_text(
        "from krn import types as T\n"
        "from krn._internals.operation import operation\n\n\n"
        "@operation\n"
        "def body(x: T.f32) -> T.f32:\n"
        "    return x * 2.0\n"
    )
    caller_file = tmp_path / "edited_caller.py"
    caller_file.write_text(
        "from krn import Vector, kernel\n"
        "from krn import types as T\n"
        "from edited_body import body\n\n\n"
        "@kernel\n"
        "def entry(x: Vector[T.f32], out: Vector[T.f32]) -> None:\n"
        "    out[0] = body(x[0])\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    caller = importlib.import_module("edited_caller")
    device = next(iter(krn.devices()))
    capture(caller.entry, target=device)
    body_file.write_text(body_file.read_text().replace("x * 2.0", "x * 3.0"))
    with pytest.raises(CaptureError, match="re-register or restart"):
        capture(caller.entry, target=device)
    sys.modules.pop("edited_caller", None)
    sys.modules.pop("edited_body", None)


def test_a_late_registration_reaches_an_already_launched_kernel() -> None:
    x = np.array([3.0], np.float32)
    devices = list(krn.devices())
    for device in devices:
        out = np.zeros(1, np.float32)
        callers.entry_scaled[device](x, out, launch=Items(1))
        assert out[0] == np.float32(6.0), (device, out)
    for vendor in (NV, Apple, AMD, CPU, Intel):
        operation.specialize(bodies.scale, vendor)(bodies.scaled_ten)
    for device in devices:
        out = np.zeros(1, np.float32)
        callers.entry_scaled[device](x, out, launch=Items(1))
        assert out[0] == np.float32(30.0), (device, out)
