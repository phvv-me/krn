"""The two measurements an Installation needs beyond its closure: bytes on disk and time in a fresh interpreter."""

import subprocess
import time
from pathlib import Path

from ..repeats.runs import run_fresh_compilation

IMPORT_TIMEOUT = 300  # seconds; an import that takes longer is treated as a hang
STDERR_TAIL = 2000  # characters of a failed child's stderr kept in its error


def installed_bytes(root: Path) -> int:
    """Bytes of the regular files under root; a symlink counts as nothing, so its target counts where it lives.

    Measure before the first import, since the bytecode an import writes would otherwise count as installed bytes.
    """
    return sum(path.lstat().st_size for path in root.rglob("*") if path.is_file(follow_symlinks=False))


def fresh_import_seconds(python: Path, module: str) -> float:
    """Wall time of a new interpreter under `python` that imports module and exits."""
    start = time.perf_counter()
    try:
        subprocess.run(
            [str(python), "-c", f"import {module}"],
            capture_output=True,
            text=True,
            timeout=IMPORT_TIMEOUT,
            check=True,
        )
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"import {module} failed in {python}: {error.stderr[-STDERR_TAIL:]}") from error
    return time.perf_counter() - start


def first_result_seconds(spec: str, *, root: Path, target: str | None = None) -> float:
    """Wall time of a new interpreter with an empty cache, from its start until the spec's first synchronized result."""
    start = time.perf_counter()
    run_fresh_compilation(spec, 1, root=root, target=target)
    return time.perf_counter() - start
