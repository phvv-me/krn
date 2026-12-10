"""The folder where a version in another language finds its inputs and leaves its outputs."""

import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

from .common import Common
from .data import Data

WORK_ROOT = Path("/tmp")
FREE_FLOOR = 30 * 2**30  # the bytes the disk keeps free, the workspace's rule: staging that would pass below it refuses


class Work:
    """A fresh folder holding one run's inputs as raw float32 in `in/<name>.bin`, C order, an input of another type also
    in its own as `in/<name>.<dtype>.bin`, and an empty `out/` for the outputs the version writes. It lives until
    `close`."""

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
        self.arguments = [f"{key}={value}" for key, value in data.sizes.items()]  # the sizes, as the driver reads them

    def close(self) -> None:
        shutil.rmtree(self.path)

    def outputs(self, expected: np.ndarray | None) -> np.ndarray:
        """The one output the version wrote, shaped in rows like the oracle, or flat when there is no oracle.

        It is float32 unless its name gives another NumPy dtype before `.bin` (`y.int32.bin`), for values float32
        cannot hold exactly, such as int32 sums past 2^24 or 32-bit hashes."""
        (path,) = (self.path / "out").glob("*.bin")
        flat = np.fromfile(path, dtype=np.dtype(path.suffixes[0][1:]) if len(path.suffixes) > 1 else np.float32)
        return flat if expected is None else flat.reshape(-1, *expected.shape[1:])
