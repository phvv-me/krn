"""A Mojo version of a benchmark example: `_mojo.mojo` compiled with `drivers/driver.mojo` into a child process, which
the host runs through `mb run --env mojo`. The child times each call on its own clock and answers on a pipe, so the
protocol's stop rules still run in Python. A binary is cached by the hash of its version and the driver, so a folder
compiles once per change."""

import hashlib
import subprocess
import sys
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from .callee import JSON, Pipe
from .common import Common
from .data import Data
from .foreign import Child, Run, Work, placement
from .placement import Placement

if TYPE_CHECKING:
    from .host import Host

DRIVER = Path(__file__).parent / "drivers" / "driver.mojo"
SHARED = "common/mojo"  # beside the example folders: the modules their versions share
ENV = "mojo"
TIMEOUT_S = 1800
CACHE = Path("/tmp/kbench-mojo")


@cache
def _workspace() -> Path:
    """The workspace `mb` runs in: the first folder above this interpreter's prefix that holds `mb.toml`.

    A campaign runs pytest in a copy outside the workspace, where `mb` would find no manifest."""
    found = next((folder for folder in Path(sys.prefix).parents if (folder / "mb.toml").exists()), None)
    if found is None:
        raise RuntimeError(f"no mb.toml above {sys.prefix}, so the Mojo environment cannot be reached")
    return found


def mb(*args: str) -> list[str]:
    return ["mb", "run", "--timeout", str(TIMEOUT_S), "--env", ENV, *args]


def _binary(version: Path) -> Path:
    """The child binary of `version`, built once for its source and the driver's.

    It is the driver with the version's folder and the shared modules on the import path, built under exact
    float32."""
    shared = version.parent.parent / SHARED
    sources = [version, DRIVER, *sorted(shared.glob("*.mojo"))]
    digest = hashlib.sha256(b"".join(source.read_bytes() for source in sources)).hexdigest()[:16]
    binary = CACHE / f"{version.parent.name}-{digest}"
    if not binary.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        partial = binary.with_name(binary.name + ".partial")
        command = mb(
            "mojo",
            "build",
            str(DRIVER),
            "-I",
            str(version.parent),
            "-I",
            str(shared),
            "--fp-mode",
            "contract=off",
            "-o",
            str(partial),
        )
        done = subprocess.run(command, capture_output=True, text=True, check=False, timeout=TIMEOUT_S, cwd=_workspace())
        if done.returncode:
            output = (done.stderr or done.stdout)[-2000:]
            raise RuntimeError(f"mojo build of {version} exited {done.returncode}: {output}")
        partial.replace(binary)
    return binary


class MojoRun(Run[JSON]):
    """A Mojo version on one size class: its child, which holds the version's job from its start."""

    @classmethod
    def build(cls, version: Path) -> None:
        _binary(version)

    @classmethod
    def open(cls, version: Path, data: Data, host: Host) -> MojoRun:
        return cls(version, data, host)

    def __init__(self, version: Path, data: Data, host: Host) -> None:
        binary = _binary(version)
        super().__init__(Work(data, Common.load(version.parent)))
        constants = [f"{key}={value}" for key, value in self.work.constants.items()]
        self._child = Child(mb(str(binary), str(self.work.path), *constants), host, cwd=_workspace())

    @property
    def callee(self) -> Pipe:
        return self._child

    def _execute(self) -> Placement:
        self._child.call(device=False)
        return placement(self._child.outputs())

    def close(self) -> None:
        self._child.close()
        self.work.close()
