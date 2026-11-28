"""The B1 review's probes as integration cases: an edited helper is refused before capture, factory closures reach their
own rows, a relative import reaches its refusal, and an exec-defined operation is refused at capture by name."""

import importlib
import sys
from pathlib import Path

import pytest

import krn
from krn.debug import capture
from krn.errors import CaptureError

from ..kernels import operation_review_callers as callers
from ..kernels.review import callers as relative_callers


def test_an_edited_helper_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    body_file = tmp_path / "helper_module.py"
    body_file.write_text(
        """from krn import types as T
from krn._internals.operation import operation


def helper(v: T.f32) -> T.f32:
    return v * 3.0


@operation
def body(x: T.f32) -> T.f32:
    return helper(x)
"""
    )
    caller_file = tmp_path / "helper_caller.py"
    caller_file.write_text(
        """from krn import Vector, kernel
from krn import types as T
from helper_module import body


@kernel
def entry(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    out[0] = body(x[0])
"""
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    caller = importlib.import_module("helper_caller")
    device = next(iter(krn.devices()))
    capture(caller.entry, target=device)
    body_file.write_text(body_file.read_text().replace("v * 3.0", "v * 5.0"))
    with pytest.raises(CaptureError, match="re-register or restart"):
        capture(caller.entry, target=device)
    sys.modules.pop("helper_caller", None)
    sys.modules.pop("helper_module", None)


def test_a_factory_closure_reaches_its_own_row_on_every_device() -> None:
    for device in krn.devices():
        if device.target.vendor == "nv":
            with pytest.raises(CaptureError, match="refused on NVIDIA"):
                capture(callers.entry_factory_no, target=device)
        else:
            capture(callers.entry_factory_no, target=device)
        capture(callers.entry_factory_ok, target=device)


def test_a_relative_import_reaches_its_refusal_on_nv() -> None:
    for device in krn.devices():
        if device.target.vendor == "nv":
            with pytest.raises(CaptureError, match="refused on NVIDIA"):
                capture(relative_callers.entry_relative, target=device)
        else:
            capture(relative_callers.entry_relative, target=device)


def test_an_exec_defined_operation_is_refused_at_capture_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    source = """from krn import types as T
from krn._internals.operation import operation


@operation
def exec_op(x: T.f32) -> T.f32:
    return x * 7.0
"""
    namespace: dict[str, object] = {}
    exec(compile(source, "<string>", "exec"), namespace)  # registering needs no source text
    monkeypatch.setattr(callers, "exec_op", namespace["exec_op"])
    device = next(iter(krn.devices()))
    with pytest.raises(CaptureError, match="no source text"):
        capture(callers.entry_exec, target=device)
