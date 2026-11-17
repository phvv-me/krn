"""compile.<vendor>.std and compile.<vendor>.march are never ignored, and compile.amd.* is refused by name.

A language standard has no flag in any toolchain krn drives (libNVVM compiles NVVM IR, llvmlite compiles LLVM IR, and
the Metal tools take none), so a set `std` is refused by name where its backend lowers or launches. `march` names the
code generation CPU on the CPU backend, which the JIT generates for this host, so it takes `native` or the host's own
name; on NVIDIA it names libNVVM's `-arch`, which is the device's own architecture. krn has no AMD backend, so every
compile.amd setting is refused when it is configured.
"""

import re
from pathlib import Path

import numpy as np
import pytest

import krn
from krn import Vector, items, kernel
from krn import types as T
from krn.debug import Artifact, Debug
from krn.errors import SettingError, TargetError
from krn.facts.targets import Target


@kernel
def add_one(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    for i in items(x):
        out[i] = x[i] + 1


def lower_for_source(arch: str, tmp_path: Path) -> None:
    """Capture and lower the kernel for `arch`, which needs no device: the printed source is the artifact."""
    target = Target.of(arch)
    captured = krn.debug.capture(add_one, target=target)
    krn.debug.inspect_kernel(captured, target, debug=Debug(keep=frozenset({Artifact.SOURCE}), dump_dir=tmp_path))


@pytest.mark.parametrize("arch", ("sm_89", "sm_120a"))
def test_std_is_refused_by_name_when_lowered_for_nvidia(arch: str, tmp_path: Path) -> None:
    with (
        krn.configure(**{"compile.cuda.std": "c++17"}),
        pytest.raises(TargetError, match=re.escape("compile.cuda.std='c++17'")),
    ):
        lower_for_source(arch, tmp_path)


def test_std_is_refused_by_name_on_cpu_and_metal_at_launch() -> None:
    x = np.arange(8, dtype=np.int32)
    for device in krn.devices():
        setting = {"cpu": "compile.cpu.std", "apple": "compile.metal.std"}.get(device.target.vendor)
        if setting is None:
            continue
        with krn.configure(**{setting: "c++17"}), pytest.raises(TargetError, match=re.escape(f"{setting}='c++17'")):
            add_one[device](krn.tensor(x, device=device), krn.empty(8, dtype=T.i32, device=device))


def test_cpu_march_takes_native_or_the_host_cpu_and_refuses_another_on_every_cpu_device() -> None:
    x = np.arange(8, dtype=np.int32)
    for device in krn.devices():
        if device.target.vendor != "cpu":
            continue
        out = krn.empty(8, dtype=T.i32, device=device)
        with krn.configure(**{"compile.cpu.march": "native"}):
            add_one[device](krn.tensor(x, device=device), out)
        np.testing.assert_array_equal(out.numpy(), x + 1, err_msg=f"march native on {device}")
        with (
            krn.configure(**{"compile.cpu.march": "not-this-cpu"}),
            pytest.raises(TargetError, match=r"compile\.cpu\.march='not-this-cpu'"),
        ):
            add_one[device](krn.tensor(x, device=device), krn.empty(8, dtype=T.i32, device=device))


def test_nvidia_march_takes_the_device_architecture_and_refuses_another(tmp_path: Path) -> None:
    with krn.configure(**{"compile.cuda.march": "sm_89"}):
        lower_for_source("sm_89", tmp_path)
    with (
        krn.configure(**{"compile.cuda.march": "sm_80"}),
        pytest.raises(TargetError, match=r"compile\.cuda\.march='sm_80'"),
    ):
        lower_for_source("sm_89", tmp_path)


@pytest.mark.parametrize("vendor", ("amd", "intel"))
@pytest.mark.parametrize("setting, value", (("opt", "2"), ("std", "c++17"), ("march", "sm_89")))
def test_amd_and_intel_compile_settings_are_refused_by_name_at_configure(vendor: str, setting: str, value: str) -> None:
    with (
        pytest.raises(SettingError, match=re.escape(f"compile.{vendor}.{setting}=")),
        krn.configure(**{f"compile.{vendor}.{setting}": value}),
    ):
        pass
