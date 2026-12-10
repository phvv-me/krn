import re
from pathlib import Path

import numpy as np
import pytest

import krn
from krn import Vector, items, kernel
from krn import types as T
from krn.debug import Artifact, Debug
from krn.errors import TargetError

STACK = re.compile(r"\[(sp|x29|rsp|rbp)\b|\(%(rsp|rbp)\)")


@kernel
def add_one(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    for i in items(x):
        out[i] = x[i] + 1


def cpu_devices() -> list[krn.host.Device]:
    return [device for device in krn.devices() if device.target.vendor == "cpu"]


def stack_references(assembly: str) -> int:
    """The instruction lines of an assembly listing that address the stack frame.

    That is Arm64's `sp` and `x29` and x86-64's `rsp` and `rbp`, where level 0 keeps every local."""
    return sum(
        1 for line in assembly.splitlines() if STACK.search(line) and not line.strip().startswith((".", "#", "//"))
    )


def test_every_level_computes_the_same_values_on_every_cpu_device() -> None:
    x = np.arange(16, dtype=np.int32) * 7 - 40
    for device in cpu_devices():
        with device:
            for level in ("0", "1", "2", "3"):
                out = krn.empty(16, dtype=T.i32, device=device)
                with krn.configure(**{"compile.cpu.opt": level}):
                    add_one(krn.tensor(x, device=device), out)
                np.testing.assert_array_equal(out.numpy(), x + 1, err_msg=f"level {level} on {device}")


def test_level_3_keeps_in_registers_the_locals_level_0_keeps_on_the_stack_on_every_cpu_device(tmp_path: Path) -> None:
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
            counts[level] = stack_references(assembly)
        assert counts["3"] < counts["0"], (device, counts)


def test_size_and_fast_compile_are_refused_by_name_on_every_cpu_device() -> None:
    x = np.arange(4, dtype=np.int32)
    for device in cpu_devices():
        with device:
            for level in ("s", "fast-compile"):
                with (
                    krn.configure(**{"compile.cpu.opt": level}),
                    pytest.raises(TargetError, match=rf"compile\.cpu\.opt='{level}'"),
                ):
                    add_one(krn.tensor(x, device=device), krn.empty(4, dtype=T.i32, device=device))
