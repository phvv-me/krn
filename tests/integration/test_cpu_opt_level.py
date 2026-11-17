"""compile.cpu.opt sets the speed level of the CPU backend: llvmlite's IR pipeline and its code generation at 0 to 3.

On every CPU device `krn.devices()` lists, each level computes the same values. The level changes the optimized module,
read through the kept assembly: level 3 leaves fewer instructions than level 0 for the same kernel. Size and
fast-compile have no llvmlite level, so they are refused by name at launch.
"""

from pathlib import Path

import numpy as np
import pytest

import krn
from krn import Vector, items, kernel
from krn import types as T
from krn.debug import Artifact, Debug
from krn.errors import TargetError


@kernel
def add_one(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    for i in items(x):
        out[i] = x[i] + 1


def cpu_devices() -> list[krn.host.Device]:
    return [device for device in krn.devices() if device.target.vendor == "cpu"]


def instructions(assembly: str) -> int:
    """The instruction lines of an assembly listing: not labels, directives or comments."""
    return sum(
        1
        for line in assembly.splitlines()
        if (text := line.strip()) and not text.endswith(":") and not text.startswith((".", "#", "//"))
    )


def test_every_level_computes_the_same_values_on_every_cpu_device() -> None:
    x = np.arange(16, dtype=np.int32) * 7 - 40
    for device in cpu_devices():
        for level in ("0", "1", "2", "3"):
            out = krn.empty(16, dtype=T.i32, device=device)
            with krn.configure(**{"compile.cpu.opt": level}):
                add_one[device](krn.tensor(x, device=device), out)
            np.testing.assert_array_equal(out.numpy(), x + 1, err_msg=f"level {level} on {device}")


def test_level_3_leaves_fewer_instructions_than_level_0_on_every_cpu_device(tmp_path: Path) -> None:
    for device in cpu_devices():
        counts = {}
        for level in ("0", "3"):
            with krn.configure(**{"compile.cpu.opt": level}):
                captured = krn.debug.capture(add_one, target=device.target)
                inspection = krn.debug.inspect_kernel(
                    captured, device.target, debug=Debug(keep=frozenset({Artifact.ASSEMBLY}), dump_dir=tmp_path)
                )
            assembly = inspection.artifacts[Artifact.ASSEMBLY]
            assert isinstance(assembly, str)
            counts[level] = instructions(assembly)
        assert counts["3"] < counts["0"], (device, counts)


def test_size_and_fast_compile_are_refused_by_name_on_every_cpu_device() -> None:
    x = np.arange(4, dtype=np.int32)
    for device in cpu_devices():
        for level in ("s", "fast-compile"):
            with (
                krn.configure(**{"compile.cpu.opt": level}),
                pytest.raises(TargetError, match=rf"compile\.cpu\.opt='{level}'"),
            ):
                add_one[device](krn.tensor(x, device=device), krn.empty(4, dtype=T.i32, device=device))
