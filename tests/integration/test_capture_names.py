import typing
from pathlib import Path

import numpy as np
import pytest

import krn
from krn import Vector, items, kernel
from krn import types as T
from krn.compiler.source import Module, capture_sources
from krn.errors import CaptureError, SettingError

if typing.TYPE_CHECKING:
    from krn import Matrix


@kernel
def scaled_by_alias(x: Vector[Scale], out: Vector[Scale]) -> None:
    for i in items(out):
        out[i] = x[i] * 2.0


@kernel
def first_column(x: Matrix[T.f32], out: Vector[T.f32]) -> None:
    for i in items(out):
        out[i] = x[i, 0]


@kernel
def string_undefined(x: "Vector[Nope]", out: Vector[T.f32]) -> None:  # noqa: F821, UP037 - the quotes are the case
    for i in items(out):
        out[i] = 1.0


@kernel
def cyclic(x: Vector[Ping], out: Vector[T.f32]) -> None:
    for i in items(out):
        out[i] = 1.0


type Ping = Pong
type Pong = Ping
type Scale = T.f32


def test_a_type_alias_defined_after_its_kernel_launches_on_every_device() -> None:
    x = np.arange(4, dtype=np.float32)
    for device in krn.devices():
        with device:
            out = krn.empty(4, dtype=T.f32, device=device)
            scaled_by_alias(krn.tensor(x, device=device), out)
            np.testing.assert_array_equal(out.numpy(), x * 2.0, err_msg=str(device.target.arch))


def test_a_name_imported_only_under_type_checking_resolves_on_every_device() -> None:
    x = np.arange(12, dtype=np.float32).reshape(4, 3)
    for device in krn.devices():
        with device:
            out = krn.empty(4, dtype=T.f32, device=device)
            first_column(krn.tensor(x, device=device), out)
            np.testing.assert_array_equal(out.numpy(), x[:, 0], err_msg=str(device.target.arch))


def test_a_string_annotation_naming_an_undefined_name_is_reported_at_capture_with_its_line() -> None:
    for device in krn.devices():
        with device:
            x = krn.tensor(np.zeros(4, np.float32), device=device)
            out = krn.empty(4, dtype=T.f32, device=device)
            with pytest.raises(CaptureError, match=r":\d+:\d+: error: undefined name `Nope`"):
                string_undefined(x, out)


def test_a_type_alias_cycle_is_refused_by_name_on_every_device() -> None:
    for device in krn.devices():
        with device:
            x = krn.tensor(np.zeros(4, np.float32), device=device)
            out = krn.empty(4, dtype=T.f32, device=device)
            with pytest.raises(CaptureError, match="type alias cycle"):
                cyclic(x, out)


def test_an_unknown_numerical_choice_is_refused_naming_the_choices() -> None:
    with pytest.raises(SettingError, match=r"numerics\.reproducibility='exact': expected"):
        krn.configure(reproducibility="exact")


def test_each_capture_reads_a_consistent_source_and_the_next_sees_edits(tmp_path: Path) -> None:
    path = tmp_path / "helper.py"
    path.write_text("def helper(): return 1")
    with capture_sources():
        first = Module.read(path)
        path.write_text("def helper(): return 2")
        assert Module.read(path) is first
    with capture_sources():
        assert Module.read(path).digest != first.digest
