"""Target facts read in a kernel body on every device `krn.devices()` lists: the Apple generation and the NVIDIA compute
capability reach the kernel where their family is captured, and a fact the body may not read is refused by name: a
fact of another family outside its arm, an undeclared class variable, an unknown name, a text fact, and an enum fact
compared with a number. The expected values are written here, not read from tables. The refusals that a type checker
would reject in a checked file are kernels written to a temporary module, which the test imports and launches.
"""

import importlib.util
import re
import sys
from pathlib import Path

import numpy as np
import pytest

import krn
from krn import Vector, items, kernel, target, targets
from krn import types as T
from krn.backends import Lowered
from krn.compiler.api import capture
from krn.errors import CaptureError
from krn.facts.targets import Target

APPLE_FAMILY = {"apple_m1": 7, "apple_m2": 8, "apple_m3": 9, "apple_m4": 9, "apple_m5": 10}
NV_SM = {
    "sm_80": 80,
    "sm_86": 86,
    "sm_89": 89,
    "sm_90a": 90,
    "sm_100a": 100,
    "sm_103a": 103,
    "sm_107a": 107,
    "sm_120a": 120,
    "sm_121a": 121,
}
PROBE = """from krn import Vector, items, kernel, target
from krn import types as T


@kernel
def probe(out: Vector[T.u32]) -> None:
    for i in items(out.shape[0]):
        if {expression} == 1:
            out[i] = 1
"""


@kernel
def apple_family(out: Vector[T.u32]) -> None:
    for i in items(out.shape[0]):
        match target:
            case targets.Apple():
                out[i] = target.family
            case _:
                out[i] = 0


@kernel
def nv_sm(out: Vector[T.u32]) -> None:
    for i in items(out.shape[0]):
        match target:
            case targets.NV():
                out[i] = target.sm
            case _:
                out[i] = 0


@kernel
def read_arch(out: Vector[T.u32]) -> None:
    for i in items(out.shape[0]):
        if target.arch == "apple_m4":
            out[i] = 1


@kernel
def compare_to_number(out: Vector[T.u32]) -> None:
    for i in items(out.shape[0]):
        if target.matrix_unit == 3:
            out[i] = 1


@kernel
def store_one(out: Vector[T.u32]) -> None:
    for i in items(out.shape[0]):
        out[i] = 1


def probe_kernel(tmp_path: Path, expression: str):
    """Import a probe kernel whose condition reads `expression`, written to a module in `tmp_path`."""
    path = tmp_path / f"probe_{abs(hash(expression))}.py"
    path.write_text(PROBE.format(expression=expression))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # a kernel finds its module by name, as an import registers it
    spec.loader.exec_module(module)
    return module.probe


def test_the_family_facts_reach_the_kernel_on_every_device() -> None:
    for device in krn.devices():
        arch = device.target.arch
        out = np.zeros(4, np.uint32)
        if isinstance(device.target, targets.Apple):
            apple_family[device](out)
            np.testing.assert_array_equal(out, [APPLE_FAMILY[arch]] * 4, err_msg=arch)
        elif isinstance(device.target, targets.NV):
            nv_sm[device](out)
            np.testing.assert_array_equal(out, [NV_SM[arch]] * 4, err_msg=arch)
        else:
            apple_family[device](out)
            np.testing.assert_array_equal(out, [0] * 4, err_msg=arch)


def test_the_sm_fact_outside_an_nvidia_arm_is_refused_by_name_on_every_device(tmp_path: Path) -> None:
    probe = probe_kernel(tmp_path, "target.sm")
    for device in krn.devices():
        if isinstance(device.target, targets.NV):
            continue
        arch = device.target.arch
        message = re.escape(f"`target.sm` is not a fact of {arch}: `sm` belongs to NV targets only")
        with pytest.raises(CaptureError, match=message):
            probe[device](np.zeros(4, np.uint32))


def test_a_class_variable_is_refused_as_a_kernel_fact_on_every_device(tmp_path: Path) -> None:
    probe = probe_kernel(tmp_path, "target._printed_matrix_unit")
    for device in krn.devices():
        arch = device.target.arch
        message = re.escape(f"`target._printed_matrix_unit` is not a fact a kernel reads on {arch}")
        with pytest.raises(CaptureError, match=message):
            probe[device](np.zeros(4, np.uint32))


def test_an_unknown_fact_is_refused_by_name_on_every_device(tmp_path: Path) -> None:
    probe = probe_kernel(tmp_path, "target.no_such_fact")
    for device in krn.devices():
        arch = device.target.arch
        with pytest.raises(CaptureError, match=re.escape(f"target {arch} has no fact `no_such_fact`")):
            probe[device](np.zeros(4, np.uint32))


def test_a_fact_that_is_text_is_refused_by_name_on_every_device() -> None:
    for device in krn.devices():
        arch = device.target.arch
        message = re.escape(f"`target.arch` is not a number, flag or enum member on {arch}")
        with pytest.raises(CaptureError, match=message):
            read_arch[device](np.zeros(4, np.uint32))


def test_an_enum_fact_compared_with_a_number_is_refused_by_name_on_every_device() -> None:
    for device in krn.devices():
        arch = device.target.arch
        message = re.escape(f"compares a MatrixUnit member with a value that is not one, on {arch}")
        with pytest.raises(CaptureError, match=message):
            compare_to_number[device](np.zeros(4, np.uint32))


def test_equal_text_on_two_arches_keys_the_lowered_kernel_differently() -> None:
    kernel_ir = capture(__file__, "store_one", target=Target.of("apple_m4"))
    text = "identical text"
    apple = Lowered(kernel=kernel_ir, target=Target.of("apple_m4"), text=text)
    nvidia = Lowered(kernel=kernel_ir, target=Target.of("sm_80"), text=text)
    again = Lowered(kernel=kernel_ir, target=Target.of("apple_m4"), text=text)
    assert apple.key != nvidia.key
    assert apple.key == again.key
