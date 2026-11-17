"""Run one kernel spec as each kind of repeat. A fresh repeat is a child interpreter that runs the same spec."""

import importlib
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

CHILD_TIMEOUT = 900  # seconds; a fresh compilation includes building the kernel
STDERR_TAIL = 2000  # characters of a child's stderr kept in its failure


def resolve(spec: str) -> Callable[[], np.ndarray]:
    """The zero-argument callable that `module:function` names, imported in this interpreter."""
    module, separator, name = spec.partition(":")
    if not module or not separator or not name:
        raise ValueError(f"a repeat spec is module:function, not {spec!r}")
    return getattr(importlib.import_module(module), name)


def run_intra(spec: str, repeats: int) -> list[np.ndarray]:
    """Call the spec `repeats` times in this interpreter, where its program compiles once and stays in memory."""
    call = resolve(spec)
    return [call() for _ in range(repeats)]


def run_fresh_process(spec: str, repeats: int, *, root: Path, target: str | None) -> list[np.ndarray]:
    """Run the spec in `repeats` new interpreters that share one cache, so only the first one compiles."""
    cache = root / "cache"
    return [_child(spec, cache, root / f"fresh-process-{index}.npy", target) for index in range(repeats)]


def run_fresh_compilation(spec: str, repeats: int, *, root: Path, target: str | None) -> list[np.ndarray]:
    """Run the spec in `repeats` new interpreters, each with its own empty cache, so each one compiles the kernel."""
    return [
        _child(spec, root / f"cache-{index}", root / f"fresh-compilation-{index}.npy", target)
        for index in range(repeats)
    ]


def _child(spec: str, cache: Path, out: Path, target: str | None) -> np.ndarray:
    out.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "KRN_CACHE_DIR": str(cache), "PYTHONPATH": os.pathsep.join(sys.path)}
    if target is not None:
        env["KRN_TARGET"] = target
    run = subprocess.run(
        [sys.executable, "-m", "krn._internals.repeats.child", spec, str(out)],
        env=env,
        capture_output=True,
        text=True,
        timeout=CHILD_TIMEOUT,
        check=False,
    )
    if run.returncode != 0:
        raise RuntimeError(f"repeat of {spec} exited {run.returncode}: {run.stderr[-STDERR_TAIL:]}")
    return np.load(out, allow_pickle=False)
