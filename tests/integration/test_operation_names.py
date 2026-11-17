"""Names in a kernel: a local that binds an operation's name runs its own value (N1), a plain function named like a
builtin is never that builtin (N2), an operation whose printed name nothing lowers is refused by name (M-8), and a
registered body that moved a line is reported as edited (m-6)."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

import krn
from krn import Items
from krn.debug import capture
from krn.errors import CaptureError
from tests.kernels import operation_names_callers as callers


def test_a_local_that_binds_an_operation_name_runs_its_own_value_on_every_device() -> None:
    x = np.array([3.0], np.float32)
    for device in krn.devices():
        out = np.zeros(1, np.float32)
        callers.entry_shadow[device](x, out, launch=Items(1))
        assert out[0] == np.float32(300.0), (device, out)


def test_the_operation_still_runs_outside_a_shadow_on_every_device() -> None:
    x = np.array([3.0], np.float32)
    for device in krn.devices():
        out = np.zeros(1, np.float32)
        callers.entry_operation[device](x, out, launch=Items(1))
        assert out[0] == np.float32(18.0), (device, out)


def test_a_plain_function_named_like_a_builtin_is_never_the_builtin_on_every_device() -> None:
    x = np.array([3.0], np.float32)
    for device in krn.devices():
        out = np.zeros(1, np.float32)
        callers.entry_fma[device](x, out, launch=Items(1))
        assert out[0] == np.float32(6.0), (device, out)


def test_a_name_bound_later_in_a_loop_is_local_before_the_loop_on_every_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "later_binding.py").write_text(
        "from krn import Vector, kernel\n"
        "from krn import types as T\n"
        "from tests.kernels.operation_names import shadowed\n\n\n"
        "@kernel\n"
        "def entry(x: Vector[T.f32], out: Vector[T.f32]) -> None:\n"
        "    out[0] = shadowed(x[0])\n"
        "    for shadowed in range(1):\n"
        "        out[0] = out[0] + 1.0\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    caller = importlib.import_module("later_binding")
    for device in krn.devices():
        with pytest.raises(CaptureError):
            capture(caller.entry, target=device)
    sys.modules.pop("later_binding", None)


def test_a_tuple_that_binds_an_operation_name_shadows_it_on_every_device() -> None:
    x = np.array([3.0], np.float32)
    for device in krn.devices():
        out = np.zeros(1, np.float32)
        callers.entry_tuple[device](x, out, launch=Items(1))
        assert out[0] == np.float32(4.0), (device, out)


def test_a_comprehension_variable_does_not_shadow_an_operation_on_every_device() -> None:
    x = np.array([3.0], np.float32)
    for device in krn.devices():
        out = np.zeros(1, np.float32)
        callers.entry_comprehension[device](x, out, launch=Items(1))
        assert out[0] == np.float32(18.0), (device, out)


def test_a_printed_name_nothing_lowers_is_refused_by_name_on_every_device() -> None:
    """An operation's printed name that its target's printer has no spelling for is refused at capture by the name of
    the operation, and so is a target that prints nothing for the operation."""
    for device in krn.devices():
        with pytest.raises(CaptureError, match="printed_fam"):
            capture(callers.entry_printed, target=device)


def test_a_body_that_moved_a_line_is_reported_as_edited(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    body_file = tmp_path / "moved_body.py"
    body_file.write_text(
        "from krn import types as T\n"
        "from krn._internals.operation import operation\n\n\n"
        "@operation\n"
        "def body(x: T.f32) -> T.f32:\n"
        "    return x * 2.0\n"
    )
    caller_file = tmp_path / "moved_caller.py"
    caller_file.write_text(
        "from krn import Vector, kernel\n"
        "from krn import types as T\n"
        "from moved_body import body\n\n\n"
        "@kernel\n"
        "def entry(x: Vector[T.f32], out: Vector[T.f32]) -> None:\n"
        "    out[0] = body(x[0])\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    caller = importlib.import_module("moved_caller")
    device = next(iter(krn.devices()))
    capture(caller.entry, target=device)
    body_file.write_text("\n" + body_file.read_text())
    with pytest.raises(CaptureError, match="was edited after it was registered: re-register or restart"):
        capture(caller.entry, target=device)
    sys.modules.pop("moved_caller", None)
    sys.modules.pop("moved_body", None)
