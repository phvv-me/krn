"""Find an unguarded read past the end: a copy of x[i] for every lane runs, and the sanitizer names the read

The device does not check indices (roadmap/01-language/math-semantics.md rule 13), so a copy with six lanes over a
four-element vector returns with no error. Lanes 0 to 3 copy `x`. Lanes 4 and 5 read `x[4]` and `x[5]`, past its end,
and copy whatever memory lies there: the values are not part of the contract, and the Apple run reads zeros. The same
launch under the sanitizer reports those reads: compute-sanitizer's memcheck on NVIDIA, and Metal's shader validation
layer on an Apple GPU. The validation layer reported one invalid load for this launch, at offset 16 (lane 4), and not
lane 5, which also reads past the end. The guarded copy, `if i < x.shape[0]`, the
form the scan example uses, reports none and leaves the lanes past the end untouched. Each launch runs as a child
process under the tool, with a timeout, and the report is read back and counted.

Milestone: 5
Topics: bounds, sanitizers
Needs: 440_threads_scan_and_compact_tile_block_and_array
"""

import logging
import sys
from pathlib import Path

import numpy as np

import krn
from krn import Blocks, Vector, grid, kernel
from krn import types as T
from krn.debug import ComputeSanitizer, Sanitizer, SanitizerTool, ShaderValidation
from krn.errors import KernelErrorGroup

log = logging.getLogger("445_threads_find_an_unguarded_read_past_the_end_with_the_sanitizer")
X = np.array([3, 1, 4, 1], np.int32)
LANES = 6


@kernel
def copy_unguarded(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    out[i] = x[i]


@kernel
def copy_guarded(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        out[i] = x[i]


KERNELS = {"unguarded": copy_unguarded, "guarded": copy_guarded}


def launch_copy(name: str) -> np.ndarray:
    """Copy `X` into six lanes of a vector filled with -1 by the named kernel, and read the result back."""
    device = krn.device()
    out = krn.tensor(np.full(LANES, -1, np.int32), device=device)
    KERNELS[name](krn.tensor(X, device=device), out, launch=Blocks(1, threads=LANES))
    device.sync()
    return out.numpy()


def checked_by_the_cpu(level: str) -> None:
    """A CPU checks each index itself, so lanes 4 and 5 are refused by name at the launch, each read named once, and
    the guarded copy leaves them untouched. No external sanitizer runs on the CPU."""
    try:
        launch_copy("unguarded")
    except KernelErrorGroup as group:
        assert len(group.exceptions) == 2 and all(
            isinstance(error, IndexError) and f"with extent {X.size}" in str(error) for error in group.exceptions
        ), str(group)
        log.info("%s the unguarded copy is refused by name: %s", level, [str(e) for e in group.exceptions])
    else:
        raise AssertionError("the CPU read past the end of x")
    guarded = launch_copy("guarded")
    assert guarded[:4].tolist() == X.tolist() and guarded[4:].tolist() == [-1, -1], guarded.tolist()
    log.info("%s the guarded copy: lanes 4 and 5 untouched, %s", level, guarded.tolist())


def main() -> None:
    if sys.argv[1:2] == ["--child"]:
        launch_copy(sys.argv[2])
        return
    device = krn.device()
    level = f"[device {device.target.arch}]"
    if device.target.vendor == "cpu":
        checked_by_the_cpu(level)
        return
    tool: SanitizerTool = (
        ShaderValidation() if device.target.vendor == "apple" else ComputeSanitizer(Sanitizer.MEMCHECK)
    )

    out = launch_copy("unguarded")
    assert out[:4].tolist() == X.tolist(), out.tolist()
    log.info("%s unchecked: lanes 0 to 3 copy x; lanes 4 and 5 read past its end and wrote %s", level, out[4:].tolist())

    found = tool.run(Path(__file__), "--child", "unguarded")
    assert found.errors >= 1, found.text
    log.info("%s sanitizer on the unguarded copy: %d report(s), child exit %d", level, found.errors, found.exit_code)

    clean = tool.run(Path(__file__), "--child", "guarded")
    assert clean.errors == 0, clean.text
    guarded = launch_copy("guarded")
    assert guarded[:4].tolist() == X.tolist() and guarded[4:].tolist() == [-1, -1], guarded.tolist()
    log.info("%s sanitizer on the guarded copy: %d reports, lanes 4 and 5 untouched", level, clean.errors)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
