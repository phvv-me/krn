"""A compile optimization level is never ignored: an unknown level is refused when it is configured, with the accepted
values, and an accepted level on a backend whose toolchain cannot take it is refused at launch, by the setting that
names it. Checked on every device `krn.devices()` lists: the Metal assembler and linker take no optimization level, so a
Metal launch with a level is refused. The CPU and libNVVM levels 0 to 3 are passed to their compilers (see
test_cpu_opt_level and test_nvidia_opt_level), and size is refused by name where no level exists. A launch with no level
set is unaffected."""

import numpy as np
import pytest

import krn
from krn import Vector, items, kernel
from krn import types as T
from krn.errors import SettingError, TargetError


@kernel
def add_one(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    for i in items(x):
        out[i] = x[i] + 1


def test_an_unknown_level_is_refused_when_configured_with_the_accepted_values() -> None:
    with (
        pytest.raises(SettingError, match=r"expected one of 0, 1, 2, 3, s, fast-compile"),
        krn.configure(**{"compile.metal.opt": "9"}),
    ):
        pass


def test_an_accepted_level_is_refused_by_name_on_apple_at_launch() -> None:
    x = np.arange(8, dtype=np.int32)
    for device in krn.devices():
        if device.target.vendor != "apple":
            continue
        with krn.configure(**{"compile.metal.opt": "2"}), pytest.raises(TargetError, match=r"compile\.metal\.opt='2'"):
            add_one[device](krn.tensor(x, device=device), krn.empty(8, dtype=T.i32, device=device))


def test_a_size_level_is_refused_by_name_on_cpu_at_launch() -> None:
    x = np.arange(8, dtype=np.int32)
    for device in krn.devices():
        if device.target.vendor != "cpu":
            continue
        with krn.configure(**{"compile.cpu.opt": "s"}), pytest.raises(TargetError, match=r"compile\.cpu\.opt='s'"):
            add_one[device](krn.tensor(x, device=device), krn.empty(8, dtype=T.i32, device=device))


def test_a_launch_with_no_level_set_is_unaffected_on_every_device() -> None:
    x = np.arange(8, dtype=np.int32)
    for device in krn.devices():
        out = krn.empty(8, dtype=T.i32, device=device)
        add_one[device](krn.tensor(x, device=device), out)
        np.testing.assert_array_equal(out.numpy(), x + 1, err_msg=f"unset level on {device}")
