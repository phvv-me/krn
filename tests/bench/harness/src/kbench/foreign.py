"""What a version written in a language other than Python shares with its host: the work folder where its inputs wait
as raw float32 and its outputs are read back, the placement its driver reports, and the run the plugin checks and
times. A version file in another language is one test per size class, like a Python version, so its host returns the
same kind of callee that the protocol times. Each host registers its run by file suffix in `host.FOREIGN`."""

import os
import shutil
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .callee import JSON, Callee, Pipe
from .common import Common
from .data import Data
from .placement import UNPLACED, Placement, RanOn
from .protocol import Flush

if TYPE_CHECKING:
    from .host import Host

WORK_ROOT = Path("/tmp")
FREE_FLOOR = 30 * 2**30  # the bytes the disk keeps free, the workspace's rule: staging that would pass below it refuses


class Child(Pipe):
    """The child process of one version on one size class, which holds the version's job from its start. The host
    flushes the caches with its own timer, as for every other callee on the machine, so the child never flushes."""

    def __init__(self, command: Sequence[str], host: Host, *, cwd: Path | None = None) -> None:
        super().__init__(command, {}, host.guard, cwd=cwd)
        self._timer = host.timer

    @property
    def flush_kind(self) -> Flush:
        return self._timer.flush_kind

    def flush(self) -> None:
        self._timer.flush()


def placement(reply: JSON) -> Placement:
    """The placement the child's `outputs` reply names."""
    match reply:
        case {"ran_on": str(ran_on), "device": str(device)}:
            return Placement(device=device, ran_on=RanOn.of_kind(ran_on))
    raise RuntimeError(f"the child reported no placement: {reply!r}")


class Work:
    """A fresh folder holding one run's inputs as raw float32 in `in/<name>.bin`, C order, an input of another type also
    in its own as `in/<name>.<dtype>.bin`, and an empty `out/` for the outputs the version writes. It lives until
    `close`."""

    def __init__(self, data: Data, common: Common) -> None:
        self._sweep()
        staged = sum(
            np.asarray(array).size * 4 + (array.nbytes if array.dtype != np.float32 else 0) for array in data.inputs
        )
        if shutil.disk_usage(WORK_ROOT).free - staged < FREE_FLOOR:
            raise RuntimeError(
                f"staging {staged / 2**30:.1f} GiB of inputs in {WORK_ROOT} would leave less than "
                f"{FREE_FLOOR // 2**30} GiB free"
            )
        self.path = Path(tempfile.mkdtemp(prefix=f"kbench-{os.getpid()}-", dir=WORK_ROOT))
        (self.path / "in").mkdir()
        (self.path / "out").mkdir()
        for name, array in zip(common.inputs, data.inputs, strict=True):
            np.ascontiguousarray(array, dtype=np.float32).tofile(self.path / "in" / f"{name}.bin")
            if array.dtype != np.float32:  # its own type too, for the values float32 rounds (codes past 2^24, float64)
                np.ascontiguousarray(array).tofile(self.path / "in" / f"{name}.{array.dtype.name}.bin")
        self.constants = {key: str(value) for key, value in data.sizes.items()}

    @staticmethod
    def _is_alive(pid: int) -> bool:
        """Whether a process of this id still runs."""
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:  # another user's process
            return True
        return True

    @staticmethod
    def _sweep() -> None:
        """Remove the work folders of runs whose process has gone.

        A run killed or cut by a bound never closes its own, and each folder holds a run's whole input."""
        for folder in WORK_ROOT.glob("kbench-*-*"):
            if (owner := folder.name.split("-")[1]).isdigit() and not Work._is_alive(int(owner)):
                shutil.rmtree(folder, ignore_errors=True)

    def close(self) -> None:
        shutil.rmtree(self.path)

    def outputs(self, expected: np.ndarray | None) -> np.ndarray:
        """The one output the version wrote, shaped in rows like the oracle, or flat when there is no oracle.

        It is float32 unless its name gives another NumPy dtype before `.bin` (`y.int32.bin`), for values float32
        cannot hold exactly, such as int32 sums past 2^24 or 32-bit hashes."""
        (path,) = (self.path / "out").glob("*.bin")
        flat = np.fromfile(path, dtype=np.dtype(path.suffixes[0][1:]) if len(path.suffixes) > 1 else np.float32)
        return flat if expected is None else flat.reshape(-1, *expected.shape[1:])


class Run[Out](ABC):
    """One version opened on one size class. `check` runs the version once and checks its output against the oracle,
    and `callee` is what the protocol times: the version's own clock, or the host's around a call the version makes.
    `placement` is what the driver reported, UNPLACED until `check` has run the version."""

    def __init__(self, work: Work) -> None:
        self.work = work
        self.placement = UNPLACED

    @classmethod
    def missing(cls) -> str | None:
        """Why this language cannot run in this environment, None when it can."""
        return None

    @classmethod
    @abstractmethod
    def build(cls, version: Path) -> None:
        """Build what the version needs before its inputs are staged.

        The compile bound covers this build and the first call, never the staging between them."""

    @classmethod
    @abstractmethod
    def open(cls, version: Path, data: Data, host: Host) -> Run[Out]:
        """Open the version file on `host` for one size class of `data`, which builds or starts what the run needs."""

    def execute(self) -> None:
        """Run the version once, its first call, leaving its outputs in the work folder."""
        self.placement = self._execute()

    def verify(self, data: Data) -> None:
        """Read the output of the first call back and check it. Raises AssertionError when it is wrong."""
        data.check(self.work.outputs(data.expected))

    @property
    @abstractmethod
    def callee(self) -> Callee[Out]:
        """The callee that the protocol times, over the version this run opened."""

    @abstractmethod
    def _execute(self) -> Placement:
        """Run the version once, leaving its outputs in the work folder, and report where it ran."""

    @abstractmethod
    def close(self) -> None:
        """Release the version and its work folder."""
