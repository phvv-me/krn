"""compile.cuda.opt sets libNVVM's optimization level, `-opt=0` to `-opt=3`.

Size and fast-compile have no libNVVM level, so they are refused by name when a kernel is lowered for an NVIDIA target.
That refusal needs no device: the kernel is captured and lowered for sm_89 and sm_120a on any machine. The levels
themselves need libNVVM on an NVIDIA card, so their case skips here and runs in the card round: every level computes the
same values, and the PTX of level 3 is shorter than the PTX of level 0 for a kernel with redundant arithmetic.
"""

from pathlib import Path

import numpy as np
import pytest

import krn
from krn import Vector, items, kernel
from krn import types as T
from krn.debug import Artifact, Debug
from krn.errors import TargetError
from krn.facts.targets import Target


@kernel
def add_one(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    for i in items(x):
        out[i] = x[i] + 1


@kernel
def redundant(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    for i in items(x):
        out[i] = (x[i] + 3) - 3


def ptx_instructions(ptx: str) -> int:
    """The instruction lines of a PTX listing: each ends with `;` and is not a directive."""
    return sum(1 for line in ptx.splitlines() if line.rstrip().endswith(";") and not line.lstrip().startswith("."))


@pytest.mark.parametrize("arch", ("sm_89", "sm_120a"))
@pytest.mark.parametrize("level", ("s", "fast-compile"))
def test_size_and_fast_compile_are_refused_by_name_when_lowered_for_nvidia(
    arch: str, level: str, tmp_path: Path
) -> None:
    target = Target.of(arch)
    captured = krn.debug.capture(add_one, target=target)
    with (
        krn.configure(**{"compile.cuda.opt": level}),
        pytest.raises(TargetError, match=rf"compile\.cuda\.opt='{level}'"),
    ):
        krn.debug.inspect_kernel(captured, target, debug=Debug(keep=frozenset({Artifact.SOURCE}), dump_dir=tmp_path))


def test_every_level_computes_the_same_values_and_level_3_shortens_the_ptx_on_nvidia(tmp_path: Path) -> None:
    devices = [device for device in krn.devices() if device.target.vendor == "nv"]
    if not devices:
        pytest.skip("no NVIDIA device on this machine: the card round runs this case")
    x = np.arange(32, dtype=np.int32) * 5 - 60
    for device in devices:
        counts = {}
        for level in ("0", "1", "2", "3"):
            out = krn.empty(32, dtype=T.i32, device=device)
            with krn.configure(**{"compile.cuda.opt": level}):
                add_one[device](krn.tensor(x, device=device), out)
            np.testing.assert_array_equal(out.numpy(), x + 1, err_msg=f"level {level} on {device}")
        for level in ("0", "3"):
            with krn.configure(**{"compile.cuda.opt": level}):
                captured = krn.debug.capture(redundant, target=device.target)
                inspection = krn.debug.inspect_kernel(
                    captured, device.target, debug=Debug(keep=frozenset({Artifact.PTX}), dump_dir=tmp_path)
                )
            ptx = inspection.artifacts[Artifact.PTX]
            assert isinstance(ptx, str)
            counts[level] = ptx_instructions(ptx)
        assert counts["3"] < counts["0"], (device, counts)
