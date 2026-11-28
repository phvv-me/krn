"""A Julia version of a benchmark example: `_julia.jl` included with `drivers/driver.jl` by `drivers/child.jl`, run in a
child process of its own. The child stages the version's inputs on the device before its first sample and times each
launch under `@sync`, so a timed sample is the device work alone. It answers on a pipe, so the protocol's stop rules
still run in Python. The drivers' project has Metal on the Mac and CUDA on Linux, on the Julia juliapkg installs."""

import subprocess
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from .callee import JSON, Pipe
from .common import Common
from .data import Data
from .foreign import Child, Run, Work, placement
from .placement import Placement

try:
    from juliapkg import executable as julia
except ImportError:  # no juliacall here, so no Julia to run the drivers with
    julia = None

if TYPE_CHECKING:
    from .host import Host

DRIVERS = Path(__file__).parent / "drivers"
CHILD = DRIVERS / "child.jl"
INSTANTIATE_TIMEOUT_S = 3600


@cache
def _instantiated_julia() -> str:
    """The Julia executable, after the drivers' project is instantiated once per process. The first run on a host
    downloads CUDA.jl or Metal.jl into the depot there, and every later run finds the packages in place."""
    if julia is None:
        raise RuntimeError("juliacall is not installed in this environment, so Julia versions cannot run")
    executable = julia()
    done = subprocess.run(
        [executable, f"--project={DRIVERS}", "-e", "using Pkg; Pkg.instantiate()"],
        capture_output=True,
        text=True,
        check=False,
        timeout=INSTANTIATE_TIMEOUT_S,
    )
    if done.returncode:
        output = (done.stderr or done.stdout)[-2000:]
        raise RuntimeError(f"instantiating the Julia drivers exited {done.returncode}: {output}")
    return executable


class JuliaRun(Run[JSON]):
    """A Julia version on one size class: its child, which holds the version's job from its start."""

    @classmethod
    def missing(cls) -> str | None:
        return None if julia is not None else "juliacall is not installed here, so Julia versions cannot run"

    @classmethod
    def build(cls, version: Path) -> None:
        """Nothing: Julia compiles a version's kernels at its first call."""

    @classmethod
    def open(cls, version: Path, data: Data, host: Host) -> JuliaRun:
        return cls(version, data, host)

    def __init__(self, version: Path, data: Data, host: Host) -> None:
        executable = _instantiated_julia()
        super().__init__(Work(data, Common.load(version.parent)))
        constants = [f"{key}={value}" for key, value in self.work.constants.items()]
        command = [executable, f"--project={DRIVERS}", str(CHILD), str(version), str(self.work.path), *constants]
        self._child = Child(command, host)

    @property
    def callee(self) -> Pipe:
        return self._child

    def _execute(self) -> Placement:
        self._child.call(device=False)
        return placement(self._child.outputs())

    def close(self) -> None:
        self._child.close()
        self.work.close()
