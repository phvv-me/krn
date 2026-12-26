import logging
import shutil
import subprocess
import sys
import tempfile
from functools import cache
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

from ...errors import TargetError
from . import toolkit
from .native_compiler import Sass

WHEEL = "nvidia-cuda-nvdisasm"
NVDISASM = "nvdisasm"
TIMEOUT = 120
UNKNOWN = "version unknown"

log = logging.getLogger(__name__)


def nvdisasm(arch: str) -> Path:
    """The first nvdisasm that answers `--version`, of the krn env's bin, the pinned wheel, the newest toolkit, then
    PATH. One that does not answer is skipped and named (13.5's dies on a 64 KiB page kernel, upstream N4); a machine
    with none refuses SASS of `arch` by name, with the remedy."""
    candidates = [tool for tool in (_wheel_tool(), toolkit.newest(NVDISASM), _on_path()) if tool is not None]
    answering = [tool for tool in candidates if not tool_version(tool).startswith(UNKNOWN)]
    for silent in candidates[: candidates.index(answering[0]) if answering else len(candidates)]:
        log.warning("skipping %s: it does not answer `--version` (%s)", silent, tool_version(silent))
    if answering:
        return answering[0]
    found = ", ".join(str(tool) for tool in candidates) or "none"
    raise TargetError(
        "SASS",
        arch,
        f"no {NVDISASM} in the krn env's bin, the {WHEEL} wheel, under /usr/local/cuda*/bin, or on PATH answered "
        f"`--version` (found: {found})",
        f"install {WHEEL} into the krn env (cuda-toolkit's nvdisasm extra), or put a CUDA toolkit's bin on PATH",
    )


def listing(cubin: bytes, tool: Path, arch: str) -> Sass:
    """The SASS of `cubin` for `arch` from `tool`, each instruction with its Python line when there is one, with the
    version of the tool that wrote it."""
    with tempfile.TemporaryDirectory(prefix="krn-sass-") as folder:
        path = Path(folder, "kernel.cubin")
        path.write_bytes(cubin)
        try:
            result = subprocess.run(
                [str(tool), "--print-line-info", str(path)],
                capture_output=True,
                text=True,
                timeout=TIMEOUT,
                check=False,
            )
        except subprocess.TimeoutExpired as timed_out:
            raise _refused(tool, arch, f"it ran past {TIMEOUT} s") from timed_out
        except OSError as cannot_start:
            raise _refused(tool, arch, f"it could not start: {cannot_start}") from cannot_start
    if result.returncode != 0:
        raise _refused(tool, arch, result.stderr.strip())
    return Sass(tool=tool_version(tool), text=result.stdout)


@cache
def tool_version(tool: Path) -> str:
    """The version lines `tool --version` prints, in one line: the tool's own words, not parsed. A tool that does not
    answer says so in its place, with its exit status and what it wrote to stderr, so a listing names the tool that
    wrote it and a skipped tool names why."""
    try:
        result = subprocess.run([str(tool), "--version"], capture_output=True, text=True, timeout=TIMEOUT, check=False)
    except subprocess.TimeoutExpired:
        return f"{UNKNOWN}: no answer"
    except OSError as cannot_start:
        return f"{UNKNOWN}: it could not start: {cannot_start}"
    if lines := [line.strip() for line in result.stdout.splitlines() if line.strip()]:
        return "; ".join(lines)
    said = " ".join(result.stderr.split()) or "nothing"
    return f"{UNKNOWN}: exit {result.returncode}, stderr {said}"


def _refused(tool: Path, arch: str, why: str) -> TargetError:
    return TargetError(
        "SASS",
        arch,
        f"{tool} ({tool_version(tool)}) could not list the {arch} cubin: {why}",
        f"install {WHEEL} into the krn env, or put on PATH a CUDA toolkit whose nvdisasm reads {arch}",
    )


def _on_path() -> Path | None:
    return None if (found := shutil.which(NVDISASM)) is None else Path(found)


def _wheel_tool() -> Path | None:
    """The krn env's nvdisasm: the one in the env's own bin, which the env pins as a conda package, else the one the
    nvidia-cuda-nvdisasm wheel ships. The name is historical; the env's bin comes first."""
    if (own := Path(sys.prefix, "bin", NVDISASM)).is_file():
        return own
    try:
        dist = distribution(WHEEL)
    except PackageNotFoundError:
        return None
    for file in dist.files or ():
        if file.name == "nvdisasm" and file.parent.name == "bin":
            return Path(str(dist.locate_file(file)))
    return None
