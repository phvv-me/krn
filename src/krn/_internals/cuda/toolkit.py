"""The executables of the CUDA toolkit, such as nvdisasm, compute-sanitizer and cuda-gdb: found on PATH, else in the
newest toolkit installed under /usr/local. A tool runs as a subprocess; finding one is not a compile step.
"""

import re
import shutil
from pathlib import Path

TOOLKIT_ROOT = Path("/usr/local")  # where a CUDA toolkit installs as cuda-<version>


def find(name: str) -> Path | None:
    """The executable `name` on PATH, else the one of the newest CUDA toolkit under TOOLKIT_ROOT, else None."""
    if (found := shutil.which(name)) is not None:
        return Path(found)
    return newest(name)


def newest(name: str) -> Path | None:
    """The executable `name` of the newest CUDA toolkit under TOOLKIT_ROOT, else None."""
    toolkits = sorted(TOOLKIT_ROOT.glob(f"cuda*/bin/{name}"), key=_version, reverse=True)
    return toolkits[0] if toolkits else None


def require(name: str) -> Path:
    """The executable `name` from `find`; a machine with none refuses by name, with the remedy."""
    if (found := find(name)) is None:
        raise RuntimeError(
            f"{name} was not found on PATH or under {TOOLKIT_ROOT}/cuda*/bin: install the CUDA toolkit, or put its bin "
            "directory on PATH"
        )
    return found


def _version(tool: Path) -> list[int]:
    """The version digits of a toolkit directory such as cuda-13.4, so 13.4 sorts above 9.2."""
    return [int(part) for part in re.findall(r"\d+", tool.parent.parent.name)]
